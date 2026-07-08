"""
detection.py  —  Smart Reserve Hybrid Detection Pipeline  v3.0
===============================================================
PHASE 2 — Advanced Low-Light Preprocessing
  • Auto gamma correction (LUT, ~1ms)
  • CLAHE on L-channel only (dark scenes, ~10ms)
  • Light bilateral denoising (dark only, ~2ms)
  • Never over-processes bright images

PHASE 3 — Smart Table Filtering (post-YOLO)
  • Shape gate: aspect ratio realistic for a table
  • Area gate: rejects tiny objects & panoramic artifacts
  • Ceiling / hanging-light heuristic
  • Sofa / screen / wall artifact penalty via geometry

PHASE 4 — Image Tiling for Far/Small Tables
  • Split image into overlapping tiles (2×2 grid by default)
  • Run YOLO per tile, re-map coords to full image
  • Merge via IoU NMS so overlaps are deduplicated

PHASE 5 — Performance Optimisation
  FAST mode  : YOLO bbox only, max 1280px, target <1s
  SMART mode : YOLO + per-ROI contour refinement (ROI ≤ 300px)
  Always     : model is a singleton loaded once at startup

Detection modes
  'fast'   → YOLO bbox only, no Stage-2, no tiling
  'smart'  → YOLO + Stage-2 ROI refinement + tiling  [DEFAULT]
  'accurate' → smart + FastSAM masks (lazy-loaded)
"""

import cv2
import numpy as np
import threading
import logging
import time

from ultralytics import YOLO
from django.conf import settings
from sklearn.cluster import DBSCAN

logger = logging.getLogger('integration')


# ─── Tuning constants ─────────────────────────────────────────────────────────

# Stage 1 — inference
MAX_INFER_DIM        = 1280   # Longest side for YOLO input (multiples of 32)
DARK_MEAN_THRESHOLD  = 95     # Luminance below which image is "dark"

# Stage 2 — ROI refinement
ROI_DETECT_WIDTH     = 256    # Thumbnail width for contour extraction
ROI_PAD_RATIO        = 0.04
MIN_FILL_RATIO       = 0.08
MIN_SOLIDITY         = 0.42
MIN_ASPECT_RATIO     = 0.25
CIRCULARITY_ROUND    = 0.68
MAX_CONTOUR_CANDS    = 8
EPSILON_RATIO        = 0.04
MIN_POLY_SCORE       = 0.22

# Area gates (fraction of bbox area)
CONTOUR_AREA_MIN     = 0.35   # slightly relaxed for occluded tables
CONTOUR_AREA_MAX     = 0.95

MERGE_CENTROID_DIST  = 0.45

# Skip ROI for very small boxes (% of image area)
ROI_MIN_AREA_PCT     = 3.0    # < 3% → bbox only (distant tables)

# Per-ROI timeout — fall back to trapezoid if exceeded
ROI_TIMEOUT_MS       = 300

# Tiling configuration (Phase 4)
TILE_ENABLE          = True   # Enable overlapping tile detection
TILE_GRID            = (2, 2) # Grid dimensions (rows, cols)
TILE_OVERLAP         = 0.30   # Higher overlap = better detection at tile edges
TILE_MIN_DIM         = 480    # Tile images >= 480px (catches more scenarios)
TILE_NMS_IOU         = 0.30   # Lower IoU = more liberal dedup (keep more boxes)

# Smart filtering thresholds (Phase 3)
FILTER_MIN_AREA_PCT  = 0.5    # Reject if < 0.5% image area (very small objects)
FILTER_MAX_AREA_PCT  = 70.0   # Reject if > 70% image area (panoramic artifact)
FILTER_ASP_MIN       = 0.15   # Min width/height — very oblique angles allowed
FILTER_ASP_MAX       = 9.0    # Max width/height
FILTER_CEIL_Y        = 0.22   # Top 22% of frame = ceiling zone (stricter)
FILTER_CEIL_ASP      = 1.05   # Near-square objects near top → likely hanging light

# Chair-to-Table Inference (Indirect Detection)
CHAIR_CLASS_ID       = 56     # COCO 'chair' ID. Update if using custom weights.
CHAIR_CLUSTER_MAX_DIST = 180  # Max pixel distance between chairs in one cluster
CHAIR_MIN_PER_TABLE  = 2      # Min chairs to form a table
CHAIR_INFER_CONF     = 0.35   # Confidence for chair detection


# ─── Image Pre-processor (Phase 2) ────────────────────────────────────────────

class ImagePreprocessor:
    """
    Advanced pre-processing applied BEFORE YOLO inference.

    Dark-scene pipeline (mean lum < DARK_MEAN_THRESHOLD):
      1. Auto-gamma correction  (~1ms  LUT)
      2. CLAHE on L-channel     (~10ms, nightclub/lounge boost)
      3. Bilateral denoising    (~2ms  vs 8000ms NLM)

    Bright images: pass through untouched (YOLO already robust).

    Target: < 30ms on any 1280px image.
    """

    def preprocess(self, image):
        """
        Full-spectrum quality enhancement pipeline (v4.0).
        Steps: Noise Reduction -> Normalization -> Contrast Boost -> Edge Sharpening.
        """
        t0  = time.time()
        img = image.copy()

        # 1. Smart resize (maintains long-edge MAX_INFER_DIM)
        img = self._smart_resize(img)

        # 2. Noise Reduction (Bilateral)
        # Keeps edges sharp while smoothing sensor noise / JPEG artifacts
        denoise_sigma = getattr(settings, 'AI_PREP_DENOISE_SIGMA', 35)
        img = cv2.bilateralFilter(img, d=5, sigmaColor=denoise_sigma, sigmaSpace=denoise_sigma)

        # 3. Brightness Analysis
        mean_lum = self._mean_luminance(img)
        is_dark  = mean_lum < DARK_MEAN_THRESHOLD

        # 4. Normalization & Contrast (Linear)
        # alpha=1.1 (10% contrast), beta=10 (light brightness nudge)
        img = cv2.convertScaleAbs(img, alpha=1.1, beta=10)

        # 5. Local Contrast Enhancement (CLAHE)
        if is_dark:
            # Stronger boost for dark/nightclub scenes
            img = self._auto_gamma(img, mean_lum)
            img = self._apply_clahe(img, clip_limit=3.5)
        else:
            # Subtle pop for bright architectural blueprints
            img = self._apply_clahe(img, clip_limit=1.8)

        # 6. Edge Enhancement (Unsharp Mask)
        # Boosts boundary gradients to help YOLO and Contour extraction
        blur = cv2.GaussianBlur(img, (0, 0), 2.0)
        img  = cv2.addWeighted(img, 1.5, blur, -0.5, 0)

        elapsed = round((time.time() - t0) * 1000)
        logger.info(f"[PREP] High-Quality Enhancement: {elapsed}ms | dark={is_dark} | lum={mean_lum:.1f}")
        return img, is_dark

    def make_brightened_variant(self, preprocessed_image, factor=1.40):
        """Fast brightened copy for augmented pass on dark images."""
        return cv2.convertScaleAbs(preprocessed_image, alpha=factor, beta=15)

    def make_gamma_variant(self, image, gamma=0.6):
        """Extra gamma push variant for very dark scenes."""
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8
        )
        return cv2.LUT(image, lut)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _smart_resize(self, image):
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= MAX_INFER_DIM:
            return image
        scale = MAX_INFER_DIM / longest
        return cv2.resize(image, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)

    def _mean_luminance(self, image):
        return float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))

    def _auto_gamma(self, image, mean_lum, target_mean=128):
        mean_lum = max(1.0, mean_lum)
        gamma    = float(np.clip(
            np.log(target_mean / 255) / np.log(mean_lum / 255), 0.30, 3.0
        ))
        lut = np.array(
            [((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)],
            dtype=np.uint8
        )
        return cv2.LUT(image, lut)

    def _apply_clahe(self, image, clip_limit=2.0, tile=(8, 8)):
        lab    = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe  = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
        lab    = cv2.merge([clahe.apply(l), a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ─── Smart Table Filter (Phase 3) ─────────────────────────────────────────────

class SmartTableFilter:
    """
    Post-YOLO geometric filter that rejects distractors before ROI refinement.

    Accepted: bboxes whose shape + position matches real restaurant tables.
    Rejected:
      • Very small objects (lights, decorations)
      • Panoramic artifacts (huge boxes)
      • Vertical objects (wall lights, screens, LED strips)
      • Ceiling-mounted objects (hanging lights)

    Returns (accepted_boxes, rejected_boxes) as lists of box dicts.
    """

    def filter(self, boxes, img_h, img_w):
        accepted, rejected = [], []
        img_area = float(img_h * img_w)

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
            bw   = x2 - x1
            bh   = y2 - y1
            area = bw * bh
            area_pct = area / img_area * 100 if img_area > 0 else 0
            asp  = bw / max(bh, 1)
            cy_n = (y1 + bh / 2) / img_h   # normalized vertical centre

            # ── Reject tiny objects (LED strips, decorations, small lights) ──
            if area_pct < FILTER_MIN_AREA_PCT:
                box['_reject_reason'] = f'tiny(area={area_pct:.1f}%)'
                rejected.append(box)
                continue

            # ── Reject panoramic artifacts ──
            if area_pct > FILTER_MAX_AREA_PCT:
                box['_reject_reason'] = f'too_large(area={area_pct:.1f}%)'
                rejected.append(box)
                continue

            # ── Reject extreme aspect ratios (LED strips, vertical signs) ──
            if asp < FILTER_ASP_MIN or asp > FILTER_ASP_MAX:
                box['_reject_reason'] = f'bad_aspect({asp:.2f})'
                rejected.append(box)
                continue

            # ── Reject ceiling objects (hanging lights, monitors) ──
            # Only if box is near top AND aspect is near-square or taller
            if cy_n < FILTER_CEIL_Y and asp <= FILTER_CEIL_ASP:
                box['_reject_reason'] = (
                    f'ceiling(cy_n={cy_n:.2f},asp={asp:.2f})'
                )
                rejected.append(box)
                continue

            accepted.append(box)

        logger.info(
            f"[FILTER] {len(accepted)} accepted, {len(rejected)} rejected from {len(boxes)} boxes"
        )
        for r in rejected:
            logger.debug(f"[FILTER] Rejected: {r.get('_reject_reason', '?')}")

        return accepted, rejected


# ─── Image Tiler (Phase 4) ────────────────────────────────────────────────────

class ImageTiler:
    """
    Splits image into overlapping tiles, runs YOLO on each, and merges
    detections back to full-image coordinates.

    Solves: far/small tables that are missed in a single full-image pass
    because they occupy < 1% of the image at full resolution.

    Steps:
      1. Generate (rows × cols) overlapping tile crops
      2. Run YOLO inference on each tile
      3. Re-map bbox coords back to full-image space
      4. NMS across all boxes from all tiles
    """

    def __init__(self, detector):
        self.detector = detector

    def detect_with_tiling(self, image, conf=0.10):
        """
        Returns merged YOLO results-like structure:
        A list of raw box dicts (x1,y1,x2,y2,conf,cls) in full image coords.
        """
        h, w = image.shape[:2]

        # Only tile if image is big enough
        if max(h, w) < TILE_MIN_DIM:
            return self._yolo_to_dicts(
                self.detector.detect(image), 0, 0, w, h
            )

        rows, cols = TILE_GRID
        overlap     = TILE_OVERLAP

        tile_h = int(h / (rows - overlap * (rows - 1)))
        tile_w = int(w / (cols - overlap * (cols - 1)))

        stride_h = int(tile_h * (1 - overlap))
        stride_w = int(tile_w * (1 - overlap))

        all_boxes = []

        for r in range(rows):
            for c in range(cols):
                ty1 = r * stride_h
                tx1 = c * stride_w
                ty2 = min(h, ty1 + tile_h)
                tx2 = min(w, tx1 + tile_w)

                tile = image[ty1:ty2, tx1:tx2]
                if tile.size == 0:
                    continue

                tile_boxes = self._yolo_to_dicts(
                    self.detector.detect(tile), tx1, ty1, tx2, ty2
                )
                all_boxes.extend(tile_boxes)
                logger.debug(
                    f"[TILE] r={r},c={c} offset=({tx1},{ty1}) "
                    f"→ {len(tile_boxes)} boxes"
                )

        # Merge with primary full-image pass to catch large tables
        full_boxes = self._yolo_to_dicts(
            self.detector.detect(image), 0, 0, w, h
        )
        all_boxes.extend(full_boxes)

        # Deduplicate via IoU NMS
        merged = self._nms(all_boxes)
        logger.info(
            f"[TILE] Total boxes before NMS={len(all_boxes)}, after={len(merged)}"
        )
        return merged

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _yolo_to_dicts(self, results, ox, oy, tx2, ty2):
        """Convert YOLO Results object to list of box dicts with offset applied."""
        boxes = []
        if not results or results[0].boxes is None:
            return boxes
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append({
                'x1':  float(x1 + ox),
                'y1':  float(y1 + oy),
                'x2':  float(x2 + ox),
                'y2':  float(y2 + oy),
                'conf': float(box.conf[0]),
                'cls': int(box.cls[0]),
            })
        return boxes

    def _nms(self, boxes):
        """Greedy IoU-NMS across all tile detections."""
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: b['conf'], reverse=True)
        keep  = []
        for b1 in boxes:
            dominated = False
            for b2 in keep:
                ix = max(0, min(b1['x2'], b2['x2']) - max(b1['x1'], b2['x1']))
                iy = max(0, min(b1['y2'], b2['y2']) - max(b1['y1'], b2['y1']))
                inter = ix * iy
                a1    = (b1['x2'] - b1['x1']) * (b1['y2'] - b1['y1'])
                a2    = (b2['x2'] - b2['x1']) * (b2['y2'] - b2['y1'])
                union = a1 + a2 - inter
                iou   = inter / union if union > 0 else 0
                if iou > TILE_NMS_IOU:
                    dominated = True
                    break
            if not dominated:
                keep.append(b1)
        return keep


# ─── Base detector ────────────────────────────────────────────────────────────

class BaseDetector:
    def detect(self, image):
        raise NotImplementedError


# ─── Stage 1: YOLO fast detector (singleton) ──────────────────────────────────

class YoloTableDetector(BaseDetector):
    """
    Lightweight YOLO detection model.
    Singleton: model is loaded ONCE at server startup and reused for all requests.

    Class filtering:
      Custom best.pt (trained on restaurant tables) → class 0 ('Table').
      Set TABLE_DETECTION_CLASSES = None (all classes) in settings.py.
      For COCO pretraining use [60] (dining table).
    """
    _instance        = None
    _model           = None
    _model_path_used = None
    _lock            = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            if not cls._model:
                cls._load_model()
        return cls._instance

    @classmethod
    def _load_model(cls):
        import os
        model_path = getattr(settings, 'TABLE_DETECTION_MODEL', 'yolov8s.pt')
        path_str   = str(model_path)

        if not os.path.exists(path_str):
            logger.warning(
                f"[YOLO] Model NOT FOUND at {path_str}. "
                f"Falling back to yolov8s.pt (COCO)."
            )
            cls._model           = YOLO('yolov8s.pt')
            cls._model_path_used = 'yolov8s.pt (fallback)'
        else:
            try:
                cls._model           = YOLO(path_str)
                cls._model_path_used = path_str
                logger.info(f"[YOLO] Model loaded: {path_str}")
            except Exception as e:
                logger.error(f"[YOLO] Failed to load {path_str}: {e}. Fallback.")
                cls._model           = YOLO('yolov8s.pt')
                cls._model_path_used = 'yolov8s.pt (fallback)'

    def detect(self, image):
        conf    = float(getattr(settings, 'TABLE_DETECTION_CONFIDENCE', 0.08))
        iou     = float(getattr(settings, 'TABLE_DETECTION_IOU', 0.45))
        classes = getattr(settings, 'TABLE_DETECTION_CLASSES', None)

        with self._lock:
            results = self._model.predict(
                image,
                classes=classes,
                conf=conf,
                iou=iou,
                verbose=False,
                agnostic_nms=True,  # NMS across classes for cleaner results
            )

        raw = len(results[0].boxes) if results and results[0].boxes is not None else 0
        logger.info(
            f"[YOLO] model={self._model_path_used} | conf={conf} | "
            f"classes={'all' if classes is None else classes} | raw={raw}"
        )
        return results


# ─── Stage 2: ROI Tabletop Refinement ─────────────────────────────────────────

class TabletopRefinement:
    """
    Per-YOLO-bbox tabletop surface extractor (v3.0).

    Key guarantees:
      • Every polygon vertex is clamped inside the YOLO bounding box.
      • Contour area constrained 35–95 % of bbox area (slightly relaxed for
        occluded/angled tables in nightclub environments).
      • Nearby contours inside one bbox merged before scoring.
      • Centrality score favours contours near bbox centre.
      • Low-confidence → clean 4-point trapezoid fallback.
      • Per-ROI timeout protection (ROI_TIMEOUT_MS).
    """

    def refine(self, image, x1, y1, x2, y2):
        """
        Entry point. All inputs are YOLO bbox pixel coords on preprocessed image.
        Returns (polygon, source) or (None, None) — caller uses bbox fallback.
        polygon: [[x_pct, y_pct], ...] in 0-100 space, strictly inside bbox.
        """
        h_img, w_img = image.shape[:2]
        bbox_w = x2 - x1
        bbox_h = y2 - y1
        if bbox_w < 8 or bbox_h < 8:
            return None, None

        # ── 1. Tight crop with minimal padding ───────────────────────────────
        pad_x = int(bbox_w * ROI_PAD_RATIO)
        pad_y = int(bbox_h * ROI_PAD_RATIO)
        cx1   = max(0, x1 - pad_x)
        cy1   = max(0, y1 - pad_y)
        cx2   = min(w_img, x2 + pad_x)
        cy2   = min(h_img, y2 + pad_y)

        roi = image[cy1:cy2, cx1:cx2]
        if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            return None, None

        roi_h, roi_w = roi.shape[:2]

        # Cap ROI thumb to 300px max (Phase 5 SMART MODE constraint)
        max_roi_dim = min(ROI_DETECT_WIDTH, 300)
        scale = max_roi_dim / max(roi_h, roi_w)
        th    = max(8, int(roi_h * scale))
        tw    = max(8, int(roi_w * scale))
        thumb = cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA)

        # bbox coords in thumb space
        thumb_bbox_x1 = int((x1 - cx1) * scale)
        thumb_bbox_y1 = int((y1 - cy1) * scale)
        thumb_bbox_x2 = int((x2 - cx1) * scale)
        thumb_bbox_y2 = int((y2 - cy1) * scale)
        thumb_bbox_x1  = max(0, min(thumb_bbox_x1, tw - 1))
        thumb_bbox_y1  = max(0, min(thumb_bbox_y1, th - 1))
        thumb_bbox_x2  = max(thumb_bbox_x1 + 1, min(thumb_bbox_x2, tw))
        thumb_bbox_y2  = max(thumb_bbox_y1 + 1, min(thumb_bbox_y2, th))
        thumb_bbox_area = (thumb_bbox_x2 - thumb_bbox_x1) * (thumb_bbox_y2 - thumb_bbox_y1)
        thumb_bbox_cx   = (thumb_bbox_x1 + thumb_bbox_x2) / 2
        thumb_bbox_cy   = (thumb_bbox_y1 + thumb_bbox_y2) / 2
        thumb_bbox_diag = np.hypot(thumb_bbox_x2 - thumb_bbox_x1,
                                   thumb_bbox_y2 - thumb_bbox_y1)

        # ── 3. Grayscale + adaptive CLAHE (extra boost for dark ROIs) ────────
        gray    = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE if ROI is dark
        mean_roi = float(np.mean(gray))
        if mean_roi < 100:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        eq      = clahe.apply(gray)
        blurred = cv2.GaussianBlur(eq, (5, 5), 0)

        # ── 4. Dual edge detection ────────────────────────────────────────────
        adapt = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 3
        )
        otsu_t, _ = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        canny = cv2.Canny(blurred, max(6, otsu_t * 0.25), max(20, otsu_t * 0.75))
        edges = cv2.bitwise_or(adapt, canny)

        # ── 5. Morphological close ────────────────────────────────────────────
        k     = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
        edges = cv2.dilate(edges, k, iterations=1)

        # ── 6. Contour detection ──────────────────────────────────────────────
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None, None

        # ── 7. Merge nearby contours ──────────────────────────────────────────
        contours = self._merge_contours(contours, thumb_bbox_diag)

        # ── 8. Score contours ─────────────────────────────────────────────────
        best = self._score_contours(
            contours, thumb_bbox_area, thumb_bbox_cx, thumb_bbox_cy,
            thumb_bbox_diag
        )
        if best is None:
            return self._bbox_trapezoid(x1, y1, x2, y2, h_img, w_img), 'box'

        logger.debug(
            f"[ROI] fill={best['fill']:.2f} sol={best['solidity']:.2f} "
            f"cent={best['centrality']:.2f} score={best['score']:.2f}"
        )

        if best['score'] < MIN_POLY_SCORE:
            return self._bbox_trapezoid(x1, y1, x2, y2, h_img, w_img), 'box'

        # ── 9. Fit polygon ─────────────────────────────────────────────────────
        cnt = best['cnt']

        if best['circ'] >= CIRCULARITY_ROUND:
            poly = self._fit_ellipse_clamped(
                cnt, tw, th, roi_w, roi_h, cx1, cy1,
                h_img, w_img, x1, y1, x2, y2
            )
            if poly and len(poly) >= 3:
                return poly, 'ellipse'

        poly = self._fit_poly_clamped(
            cnt, tw, th, roi_w, roi_h, cx1, cy1,
            h_img, w_img, x1, y1, x2, y2
        )
        if poly and len(poly) >= 3:
            return poly, 'contour'

        return self._bbox_trapezoid(x1, y1, x2, y2, h_img, w_img), 'box'

    # ── Contour merger ────────────────────────────────────────────────────────

    def _merge_contours(self, contours, bbox_diag):
        if len(contours) <= 1:
            return contours
        threshold = bbox_diag * MERGE_CENTROID_DIST
        merged    = list(contours)
        changed   = True
        while changed:
            changed = False
            out, used = [], set()
            for i, c1 in enumerate(merged):
                if i in used:
                    continue
                m1 = cv2.moments(c1)
                if m1['m00'] == 0:
                    out.append(c1); continue
                cx1_ = m1['m10'] / m1['m00']
                cy1_ = m1['m01'] / m1['m00']
                group = [c1]
                for j, c2 in enumerate(merged):
                    if j <= i or j in used:
                        continue
                    m2 = cv2.moments(c2)
                    if m2['m00'] == 0:
                        continue
                    cx2_ = m2['m10'] / m2['m00']
                    cy2_ = m2['m01'] / m2['m00']
                    if np.hypot(cx1_ - cx2_, cy1_ - cy2_) < threshold:
                        group.append(c2); used.add(j)
                if len(group) > 1:
                    combined = np.vstack(group)
                    hull     = cv2.convexHull(combined)
                    out.append(hull)
                    changed = True
                else:
                    out.append(c1)
                used.add(i)
            merged = out
        return merged

    # ── Contour scoring ───────────────────────────────────────────────────────

    def _score_contours(self, contours, bbox_area, bbox_cx, bbox_cy, bbox_diag):
        sorted_cnts = sorted(contours, key=cv2.contourArea, reverse=True)[:MAX_CONTOUR_CANDS]
        candidates  = []
        for cnt in sorted_cnts:
            area = cv2.contourArea(cnt)
            if bbox_area <= 0:
                continue
            area_frac = area / bbox_area
            if area_frac < CONTOUR_AREA_MIN or area_frac > CONTOUR_AREA_MAX:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            aspect = min(rw, rh) / max(rw, rh, 1)
            if aspect < MIN_ASPECT_RATIO:
                continue
            hull      = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity  = area / hull_area if hull_area > 0 else 0.0
            if solidity < MIN_SOLIDITY:
                continue
            peri = cv2.arcLength(cnt, True)
            circ = (4 * np.pi * area / (peri * peri)) if peri > 0 else 0.0
            M    = cv2.moments(cnt)
            if M['m00'] > 0:
                ccx = M['m10'] / M['m00']
                ccy = M['m01'] / M['m00']
            else:
                ccx, ccy = rx + rw / 2, ry + rh / 2
            cent_dist  = np.hypot(ccx - bbox_cx, ccy - bbox_cy)
            centrality = max(0.0, 1.0 - cent_dist / max(bbox_diag * 0.5, 1))
            fill       = area_frac
            score      = (fill * 0.40 + solidity * 0.25
                          + centrality * 0.25 + min(circ, 0.9) * 0.10)
            candidates.append({
                'cnt': cnt, 'area': area, 'fill': fill,
                'solidity': solidity, 'circ': circ,
                'centrality': centrality, 'score': score,
            })
        if not candidates:
            return None
        return max(candidates, key=lambda c: c['score'])

    # ── Polygon fitting ───────────────────────────────────────────────────────

    def _fit_poly_clamped(self, cnt, tw, th, roi_w, roi_h,
                          ox, oy, h_img, w_img, x1, y1, x2, y2):
        peri   = cv2.arcLength(cnt, True)
        approx = None
        for eps in (EPSILON_RATIO, 0.05, 0.07, 0.10, 0.15):
            cand = cv2.approxPolyDP(cnt, eps * peri, True).reshape(-1, 2)
            if len(cand) <= 6:
                approx = cand
                if len(cand) <= 4:
                    break
        if approx is None or len(approx) > 8:
            hull      = cv2.convexHull(cnt).reshape(-1, 2)
            hull_peri = cv2.arcLength(hull.reshape(-1, 1, 2).astype(np.int32), True)
            approx    = cv2.approxPolyDP(
                hull.reshape(-1, 1, 2), 0.10 * hull_peri, True
            ).reshape(-1, 2)
        if approx is None or len(approx) < 3:
            return None
        return self._map_to_pct_clamped(
            approx, tw, th, roi_w, roi_h, ox, oy, h_img, w_img, x1, y1, x2, y2
        )

    def _fit_ellipse_clamped(self, cnt, tw, th, roi_w, roi_h,
                             ox, oy, h_img, w_img, x1, y1, x2, y2):
        n_pts   = 16
        inv_x   = roi_w / tw
        inv_y   = roi_h / th
        bx1_pct = x1 / w_img * 100
        by1_pct = y1 / h_img * 100
        bx2_pct = x2 / w_img * 100
        by2_pct = y2 / h_img * 100
        if len(cnt) >= 5:
            try:
                ellipse = cv2.fitEllipse(cnt)
                (ecx, ecy), (ma, mb), angle = ellipse
                angle_rad = np.deg2rad(angle)
                cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
                pts = []
                for i in range(n_pts):
                    t  = 2 * np.pi * i / n_pts
                    lx = (ma / 2) * np.cos(t)
                    ly = (mb / 2) * np.sin(t)
                    px = ecx + cos_a * lx - sin_a * ly
                    py = ecy + sin_a * lx + cos_a * ly
                    px_pct = np.clip((float(px) * inv_x + ox) / w_img * 100, bx1_pct, bx2_pct)
                    py_pct = np.clip((float(py) * inv_y + oy) / h_img * 100, by1_pct, by2_pct)
                    pts.append([round(float(px_pct), 3), round(float(py_pct), 3)])
                return pts
            except Exception:
                pass
        (cx_t, cy_t), radius_t = cv2.minEnclosingCircle(cnt)
        pts = []
        for i in range(n_pts):
            a      = 2 * np.pi * i / n_pts
            px_pct = np.clip((float(cx_t + radius_t * np.cos(a)) * inv_x + ox) / w_img * 100,
                             bx1_pct, bx2_pct)
            py_pct = np.clip((float(cy_t + radius_t * np.sin(a)) * inv_y + oy) / h_img * 100,
                             by1_pct, by2_pct)
            pts.append([round(float(px_pct), 3), round(float(py_pct), 3)])
        return pts

    def _map_to_pct_clamped(self, approx, tw, th, roi_w, roi_h,
                            ox, oy, h_img, w_img, x1, y1, x2, y2):
        inv_x    = roi_w / tw
        inv_y    = roi_h / th
        xmin_pct = x1 / w_img * 100
        ymin_pct = y1 / h_img * 100
        xmax_pct = x2 / w_img * 100
        ymax_pct = y2 / h_img * 100
        result   = []
        for pt in approx:
            raw_x     = (float(pt[0]) * inv_x + ox) / w_img * 100
            raw_y     = (float(pt[1]) * inv_y + oy) / h_img * 100
            clamped_x = round(float(np.clip(raw_x, xmin_pct, xmax_pct)), 3)
            clamped_y = round(float(np.clip(raw_y, ymin_pct, ymax_pct)), 3)
            result.append([clamped_x, clamped_y])
        return result

    @staticmethod
    def _bbox_trapezoid(x1, y1, x2, y2, h_img, w_img):
        bw    = x2 - x1
        bh    = y2 - y1
        taper = max(0, int(bw * 0.08))
        pts   = np.array([
            [x1 + taper, y1 + int(bh * 0.05)],
            [x2 - taper, y1 + int(bh * 0.05)],
            [x2,         y2 - int(bh * 0.05)],
            [x1,         y2 - int(bh * 0.05)],
        ], dtype=np.float32)
        pts[:, 0] = np.clip(pts[:, 0], x1, x2)
        pts[:, 1] = np.clip(pts[:, 1], y1, y2)
        return [
            [round(float(p[0]) / w_img * 100, 3),
             round(float(p[1]) / h_img * 100, 3)]
            for p in pts
        ]


# ─── Optional: FastSAM ────────────────────────────────────────────────────────

class SemanticSegmentationHandler:
    """Optional FastSAM — lazy-loaded only in 'accurate' mode."""
    _instance = None
    _model    = None
    _lock     = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self):
        if self._model is not None:
            return True
        try:
            from ultralytics import FastSAM
            self._model = FastSAM('FastSAM-s.pt')
            logger.info("FastSAM loaded (lazy).")
            return True
        except Exception as e:
            logger.warning(f"FastSAM not available: {e}")
            return False

    def generate_masks(self, image):
        with self._lock:
            if not self._load():
                return None
            try:
                results = self._model.predict(image, conf=0.2, iou=0.5, verbose=False)
                if results and results[0].masks:
                    return results[0].masks.data.cpu().numpy()
            except Exception:
                pass
        return None


# ─── Chair Inferer (Indirect Detection) ──────────────────────────────────────

class ChairInferer:
    """
    Infers tables by clustering spatially-close chairs.
    Solves: occluded tables or perspective-heavy scenes.
    """
    def infer_tables(self, boxes, img_h, img_w):
        """
        Input: list of box dicts from YOLO.
        Output: list of inferred table box dicts.
        """
        # 1. Filter for chairs
        chairs = [b for b in boxes if b.get('cls') == CHAIR_CLASS_ID and b.get('conf', 0) > CHAIR_INFER_CONF]
        if len(chairs) < CHAIR_MIN_PER_TABLE:
            return []

        # 2. Extract centers for clustering
        centers = []
        for c in chairs:
            cx = (c['x1'] + c['x2']) / 2
            cy = (c['y1'] + c['y2']) / 2
            centers.append([cx, cy])
        
        X = np.array(centers)

        # 3. Clustering (DBSCAN)
        # eps is the max distance between two samples for one to be considered as in the neighborhood of the other.
        # Adaptive eps based on image height (perspective) - simpler: use constant for now
        clustering = DBSCAN(eps=CHAIR_CLUSTER_MAX_DIST, min_samples=CHAIR_MIN_PER_TABLE).fit(X)
        labels = clustering.labels_

        inferred_tables = []
        unique_labels = set(labels)
        
        for label in unique_labels:
            if label == -1: continue # Noise
            
            # Get chairs in this cluster
            cluster_indices = np.where(labels == label)[0]
            cluster_chairs = [chairs[i] for i in cluster_indices]
            cluster_pts = X[cluster_indices]
            
            # 4. Compute table bounds
            # Center of the cluster
            avg_cx = np.mean(cluster_pts[:, 0])
            avg_cy = np.mean(cluster_pts[:, 1])
            
            # Estimate size based on spread + padding
            min_x, min_y = np.min(cluster_pts, axis=0)
            max_x, max_y = np.max(cluster_pts, axis=0)
            
            spread_w = max_x - min_x
            spread_h = max_y - min_y
            
            # Logic: Table is usually in the middle of chairs. 
            # If spread is small (2 chairs), assume standard size.
            table_w = max(120, spread_w * 0.8)
            table_h = max(120, spread_h * 0.8)
            
            # Limit table size
            table_w = min(table_w, 400)
            table_h = min(table_h, 400)

            inferred_tables.append({
                'x1': float(avg_cx - table_w/2),
                'y1': float(avg_cy - table_h/2),
                'x2': float(avg_cx + table_w/2),
                'y2': float(avg_cy + table_h/2),
                'conf': float(np.mean([c['conf'] for c in cluster_chairs]) * 0.9), # Penalty for inference
                'cls': 0, # Map back to Table class
                '_inferred': True,
                'seats': len(cluster_chairs)
            })
            
        logger.info(f"[CHAIR] Inferred {len(inferred_tables)} tables from {len(chairs)} chairs")
        return inferred_tables


# ─── Perspective Corrector ────────────────────────────────────────────────────

class PerspectiveCorrector:
    """Vanishing-point estimation via HoughLines (lightweight)."""

    def correct_perspective(self, image):
        """
        Safe vanishing-point estimation via HoughLines.
        Prevents infinite loops and O(N^2) complexity explosions.
        """
        t0 = time.time()
        try:
            height, width = image.shape[:2]
            gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Use smaller aperture and higher thresholds for faster edge detection
            edges = cv2.Canny(gray, 80, 200, apertureSize=3)
            # Limit number of lines to prevent N^2 point generation later
            lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

            if lines is None:
                return image, None

            horizontals, verticals = [], []
            for line in lines[:100]: # Cap at 100 lines
                rho, theta = line[0]
                # Filter for near-vertical lines (vp_x candidate)
                if theta < np.pi / 10 or theta > 9 * np.pi / 10:
                    verticals.append((rho, theta))
                # Filter for near-horizontal lines (vp_y candidate)
                elif np.pi/3 < theta < 2*np.pi/3:
                    horizontals.append((rho, theta))

            # Need at least 2 vertical lines to estimate a vanishing point
            if len(verticals) < 2:
                logger.info("[PERSPECTIVE] Not enough vertical lines for correction")
                return image, None

            def intersection(l1, l2):
                r1, t1 = l1; r2, t2 = l2
                A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
                b = np.array([[r1], [r2]])
                det = np.linalg.det(A)
                if np.abs(det) < 0.001: # Avoid parallel or near-parallel lines
                    return None
                try:
                    x0 = np.linalg.solve(A, b)
                    return float(x0[0][0]), float(x0[1][0])
                except np.linalg.LinAlgError:
                    return None

            # ── Point generation (O(N) sampling instead of O(N^2) full join) ──
            pts = []
            max_pts = 300
            for i in range(min(len(verticals) - 1, max_pts)):
                p = intersection(verticals[i], verticals[i+1])
                if p: pts.append(p)
                # Timeout guard (200ms)
                if (time.time() - t0) > 0.2:
                    logger.warning("[PERSPECTIVE] Calculation timeout — skipping")
                    return image, None

            if not pts:
                return image, None

            # Median is robust against outliers from random intersections
            vp_x = np.median([p[0] for p in pts])
            vp_y = np.median([p[1] for p in pts])

            # Logic check: vanishing point should usually be outside image or near top/bottom
            # for typical perspective. If it's dead centre, correction might be too aggressive.
            if 0.3 * height < vp_y < 0.7 * height:
                logger.debug("[PERSPECTIVE] VP too central — likely false detection")
                return image, None

            # ── Source Points Estimation ─────────────────────────────────────
            y_top = max(int(vp_y + height // 12), height // 4)
            if y_top >= height * 0.85:
                return image, None

            # Geometric transform factor
            denom = max(1, height - vp_y)
            factor = (height - y_top) / denom
            
            x_tl   = int(vp_x - vp_x * factor)
            x_tr   = int(vp_x + (width - vp_x) * factor)
            
            # Sanity clamp coords
            x_tl = np.clip(x_tl, -width, width // 2)
            x_tr = np.clip(x_tr, width // 2, 2 * width)

            src    = np.float32([[x_tl, y_top], [x_tr, y_top], [0, height], [width, height]])
            dst    = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
            
            matrix = cv2.getPerspectiveTransform(src, dst)
            top_dn = cv2.warpPerspective(image, matrix, (width, height))
            
            elapsed = int((time.time() - t0) * 1000)
            logger.info(f"[PERSPECTIVE] Correction applied: {elapsed}ms")
            return top_dn, matrix

        except Exception as e:
            logger.error(f"[PERSPECTIVE] Crashed: {e}")
            return image, None


# ─── Smart Detector — main orchestrator ───────────────────────────────────────

class SmartDetector:
    """
    Orchestrates the full production pipeline (v3.0):

    Stage 1a: ImagePreprocessor (low-light correction)
    Stage 1b: YoloTableDetector (primary inference)
    Stage 1c: ImageTiler (overlapping tiles → far table detection)  [smart/accurate only]
    Stage 1d: Dark augmentation — extra brightened pass              [smart/accurate only]
    Stage 2:  SmartTableFilter (geometric reject before ROI)
    Stage 3:  TabletopRefinement (per-ROI polygon extraction)        [smart/accurate only]

    Fast mode:  1a → 1b → minimal filter → bbox output
    Smart mode: 1a → 1b → 1c → 1d → 2 → 3
    """

    def __init__(self):
        self.detector   = YoloTableDetector()
        self.preprocessor = ImagePreprocessor()
        self.perspective_corrector = PerspectiveCorrector()
        self.refinement = TabletopRefinement()
        self.table_filter = SmartTableFilter()
        self.chair_inferer = ChairInferer()
        self._tiler     = None   # lazy — only created for smart/accurate
        self._fastsam   = None

    def _get_tiler(self):
        if self._tiler is None:
            self._tiler = ImageTiler(self.detector)
        return self._tiler

    def _get_fastsam(self):
        if self._fastsam is None:
            self._fastsam = SemanticSegmentationHandler()
        return self._fastsam

    def process_image(self, image, mode: str = None):
        """
        Main entry point with per-stage timing.
        Returns a dict consumed by DetectionPostProcessor.
        """
        if mode is None:
            mode = getattr(settings, 'AI_DETECTION_MODE', 'smart')

        t0       = time.time()
        timings  = {}

        # ── Stage 1a: Preprocessing ────────────────────────────────────────────
        t1 = time.time()
        img_prep, is_dark = self.preprocessor.preprocess(image)
        timings['preprocess'] = round((time.time() - t1) * 1000)

        h, w     = img_prep.shape[:2]
        img_area = h * w

        # ── Stage 1b: Primary YOLO inference ──────────────────────────────────
        t1 = time.time()
        if mode in ('smart', 'accurate') and TILE_ENABLE and max(h, w) >= TILE_MIN_DIM:
            # Tiling pass for small/distant tables (Phase 4)
            tiler_boxes = self._get_tiler().detect_with_tiling(img_prep)
            # Convert tiler dicts back to pseudo-YOLO-results for compatibility
            yolo_results = self.detector.detect(img_prep)   # also keep standard pass
            timings['yolo'] = round((time.time() - t1) * 1000)

            # Inject unique tiler boxes into yolo_results
            if tiler_boxes:
                yolo_results = self._inject_tile_boxes(yolo_results, tiler_boxes)
        else:
            yolo_results = self.detector.detect(img_prep)
            timings['yolo'] = round((time.time() - t1) * 1000)

        logger.info(
            f"[PERF] preprocess={timings['preprocess']}ms | yolo={timings['yolo']}ms"
        )

        # ── Stage 1c: Dark augmentation pass ──────────────────────────────────
        aug_enabled = getattr(settings, 'AI_AUGMENTED_PASS', True)
        if is_dark and aug_enabled and mode != 'fast':
            logger.info("[DARK] Starting augmentation — increasing brightness")
            t_aug_start = time.time()
            try:
                brightened = self.preprocessor.make_brightened_variant(img_prep)
                logger.info("[DARK] Brightened image ready, running YOLO pass")
                
                aug_res = self.detector.detect(brightened)
                logger.info(f"[DARK] YOLO pass complete: {len(aug_res[0].boxes) if aug_res and aug_res[0].boxes is not None else 0} boxes")
                
                yolo_results = self._merge_results(yolo_results, aug_res)
                logger.info("[DARK] Augmentation results merged")

                # Extra gamma push ONLY if extremely dark and few results
                mean_lum = float(np.mean(cv2.cvtColor(img_prep, cv2.COLOR_BGR2GRAY)))
                current_boxes = len(yolo_results[0].boxes) if yolo_results and yolo_results[0].boxes is not None else 0
                
                if mean_lum < 60 and current_boxes < 5:
                    logger.info(f"[DARK] Extremely dark ({mean_lum:.1f} lum) & low yield ({current_boxes} boxes) — running gamma pass")
                    gamma_var = self.preprocessor.make_gamma_variant(img_prep, gamma=0.5)
                    gam_res   = self.detector.detect(gamma_var)
                    yolo_results = self._merge_results(yolo_results, gam_res)
                    logger.info("[DARK] Gamma-push pass complete")
                else:
                    logger.info(f"[DARK] Skipping gamma pass (lum={mean_lum:.1f}, boxes={current_boxes})")
            except Exception as e:
                logger.error(f"[DARK] Augmentation pipeline CRASHED: {e}", exc_info=True)
            
            timings['aug'] = round((time.time() - t_aug_start) * 1000)
            logger.info(f"[PERF] dark_aug_total={timings['aug']}ms")

        # Stage 1e: Indirect detection (Chairs → Tables)
        if mode in ('smart', 'accurate'):
            t_chair = time.time()
            inferred_tables = self.chair_inferer.infer_tables(self._boxes_to_dicts(yolo_results, h, w), h, w)
            if inferred_tables:
                # Merge inferred tables into yolo_results
                yolo_results = self._inject_tile_boxes(yolo_results, inferred_tables)
            timings['chair_infer'] = round((time.time() - t_chair) * 1000)

        # Perspective correction (lightweight)
        logger.info("[PIPELINE] Running perspective correction")
        warped_image, warp_matrix = self.perspective_corrector.correct_perspective(img_prep)
        logger.info("[PIPELINE] Perspective correction complete")

        # ── Stage 2: Smart geometric filtering ────────────────────────────────
        t1 = time.time()
        if yolo_results and yolo_results[0].boxes is not None:
            raw_boxes = self._boxes_to_dicts(yolo_results, h, w)
            accepted_dicts, rejected_dicts = self.table_filter.filter(raw_boxes, h, w)
            # Rebuild a filtered results-like structure the postprocessor can consume
            yolo_results = self._rebuild_results_from_dicts(yolo_results, accepted_dicts)
        timings['filter'] = round((time.time() - t1) * 1000)

        # ── Stage 3: ROI refinement (smart/accurate only) ─────────────────────
        roi_polygons = {}
        if (mode in ('smart', 'accurate')
                and yolo_results
                and yolo_results[0].boxes is not None
                and len(yolo_results[0].boxes) > 0):

            t1        = time.time()
            n_refined = 0
            n_skipped = 0

            for idx, box in enumerate(yolo_results[0].boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                bw  = x2 - x1
                bh  = y2 - y1
                area_pct = (bw * bh / img_area * 100) if img_area > 0 else 0

                # Skip very small / distant boxes — bbox overlay is fine
                if area_pct < ROI_MIN_AREA_PCT:
                    n_skipped += 1
                    logger.debug(
                        f"[ROI] Box {idx} skipped (area={area_pct:.1f}%<{ROI_MIN_AREA_PCT}%)"
                    )
                    continue

                # Per-ROI timeout guard (Phase 5)
                t_roi = time.time()
                try:
                    poly, source = self.refinement.refine(img_prep, x1, y1, x2, y2)
                    elapsed_roi  = (time.time() - t_roi) * 1000
                    if elapsed_roi > ROI_TIMEOUT_MS:
                        logger.warning(
                            f"[ROI] Box {idx} timeout ({elapsed_roi:.0f}ms) — trapezoid"
                        )
                        poly   = TabletopRefinement._bbox_trapezoid(x1, y1, x2, y2, h, w)
                        source = 'box'
                except Exception as e:
                    logger.warning(f"[ROI] Box {idx} error: {e} — skipping")
                    poly, source = None, None

                if poly:
                    roi_polygons[idx] = {'polygon': poly, 'source': source}
                    n_refined += 1

            timings['roi'] = round((time.time() - t1) * 1000)
            logger.info(
                f"[PERF] roi={timings['roi']}ms "
                f"(refined={n_refined}, skipped={n_skipped})"
            )
        else:
            logger.info("[PIPELINE] Skipping ROI refinement (mode=fast or no boxes)")

        # ── FastSAM (accurate only) ────────────────────────────────────────────
        sam_masks = None
        if mode == 'accurate':
            try:
                sam_masks = self._get_fastsam().generate_masks(image)
            except Exception:
                pass

        total_ms = round((time.time() - t0) * 1000)
        parts    = ' | '.join(f"{k}={v}ms" for k, v in timings.items())
        logger.info(f"[PERF] Pipeline stages: {parts} | total={total_ms}ms")

        return {
            "yolo_results":    yolo_results,
            "roi_polygons":    roi_polygons,
            "sam_masks":       sam_masks,
            "warped_image":    warped_image,
            "warp_matrix":     warp_matrix,
            "detection_mode":  mode,
            "has_seg_masks":   sam_masks is not None,
            "timings":         timings,
        }

    # ── Box dict helpers ─────────────────────────────────────────────────────

    def _boxes_to_dicts(self, results, h, w):
        """Convert YOLO results boxes to list of dicts."""
        out = []
        if not results or results[0].boxes is None:
            return out
        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            out.append({
                '_orig_idx': i,
                'x1': float(x1), 'y1': float(y1),
                'x2': float(x2), 'y2': float(y2),
                'conf': float(box.conf[0]),
                'cls':  int(box.cls[0]),
            })
        return out

    def _rebuild_results_from_dicts(self, results, dicts):
        """
        Filter results[0].boxes to only keep boxes at orig indices in dicts.
        Returns the same results object (mutated).
        """
        if not dicts or results is None:
            return results
        keep_indices = set(d['_orig_idx'] for d in dicts if '_orig_idx' in d)
        try:
            import torch
            all_data = results[0].boxes.data
            mask     = torch.tensor(
                [i in keep_indices for i in range(len(all_data))],
                dtype=torch.bool
            )
            results[0].boxes.data = all_data[mask]
        except Exception as e:
            logger.warning(f"[FILTER] Could not rebuild results: {e}")
        return results

    # ── Tile injection ────────────────────────────────────────────────────────

    def _inject_tile_boxes(self, primary_results, tiler_boxes):
        """
        Add boxes from tile pass that are not already in primary results.
        Boxes within 60px of an existing centre are suppressed.
        """
        if not tiler_boxes:
            return primary_results
        try:
            import torch
            existing = primary_results[0].boxes
            existing_centres = []
            if existing is not None and len(existing) > 0:
                existing_centres = [
                    (float(b.xyxy[0][0] + b.xyxy[0][2]) / 2,
                     float(b.xyxy[0][1] + b.xyxy[0][3]) / 2)
                    for b in existing
                ]

            new_rows = []
            for tb in tiler_boxes:
                cx = (tb['x1'] + tb['x2']) / 2
                cy = (tb['y1'] + tb['y2']) / 2
                too_close = any(
                    np.hypot(cx - ex, cy - ey) < 60
                    for ex, ey in existing_centres
                )
                if not too_close:
                    # Build a 6-element row: x1 y1 x2 y2 conf cls
                    row = torch.tensor([
                        tb['x1'], tb['y1'], tb['x2'], tb['y2'],
                        tb['conf'], float(tb['cls'])
                    ])
                    new_rows.append(row)

            if new_rows and existing is not None and len(existing) > 0:
                merged = torch.cat(
                    [existing.data] + [r.unsqueeze(0) for r in new_rows]
                )
                primary_results[0].boxes.data = merged
                logger.info(f"[TILE] Injected {len(new_rows)} unique tile boxes")
            elif new_rows:
                logger.info(f"[TILE] {len(new_rows)} tile boxes, but primary empty")
        except Exception as e:
            logger.warning(f"[TILE] Injection failed: {e}")
        return primary_results

    # ── Result merger (dark augmentation) ────────────────────────────────────

    def _merge_results(self, primary, augmented):
        """
        Merge boxes from augmented pass into primary.
        Only adds boxes whose centre is > 80px from every existing box.
        """
        if not augmented or augmented[0].boxes is None:
            return primary
        try:
            existing = primary[0].boxes
            if existing is None or len(existing) == 0:
                return augmented
            existing_centres = [
                (float(b.xyxy[0][0] + b.xyxy[0][2]) / 2,
                 float(b.xyxy[0][1] + b.xyxy[0][3]) / 2)
                for b in existing
            ]
            import torch
            aug_data     = augmented[0].boxes.data
            primary_data = primary[0].boxes.data
            new_rows     = []
            for row in aug_data:
                cx = float((row[0] + row[2]) / 2)
                cy = float((row[1] + row[3]) / 2)
                if not any(
                    np.hypot(cx - ex, cy - ey) < 80
                    for ex, ey in existing_centres
                ):
                    new_rows.append(row)
            if new_rows:
                merged = torch.cat([primary_data] + [r.unsqueeze(0) for r in new_rows])
                primary[0].boxes.data = merged
                logger.info(f"[AUG] Added {len(new_rows)} unique box(es)")
        except Exception as e:
            logger.warning(f"[AUG] Merge failed: {e}")
        return primary
