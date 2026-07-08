"""
postprocessing.py  —  Smart Reserve Detection Post-Processor  v3.0
====================================================================
Improvements for nightclub / lounge / restaurant scenes:

  • Relaxed MIN_TABLE_AREA_PCT (0.8%) — catches small far-away tables
  • Relaxed SANE_ASP_MIN (0.18) — allows foreshortened table angles
  • Rescue logic upgraded: lower conf threshold, improved chair proximity
  • Dynamic threshold floor lowered (0.04) for dark low-confidence scenes
  • Label nudge improved: wider nudge range
  • Distractor penalty applied for ceiling / high-y objects
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger('integration')


# ─── Tuning constants ──────────────────────────────────────────────────────────

CIRCULARITY_ROUND   = 0.70   # High circularity → round table

# Area gates (% of image area)
MIN_TABLE_AREA_PCT  = 0.5    # < 0.5% = too small (but 0.5% is roughly a coaster)
DISTANT_AREA_PCT    = 3.0    # < 3.0% → 'distant' flag (subtle overlay)

# Aspect ratio gates
SANE_ASP_MIN        = 0.15   # Very foreshortened/oblique tables still accepted
SANE_ASP_MAX        = 8.0    # Wider than this → definitely not a table

# Ceiling heuristic
CEILING_Y_THRESHOLD = 0.28   # Top 28% of frame = ceiling zone
CEILING_ASP_MAX     = 1.10   # Near-square objects near top → likely hanging light

# Rescue pass thresholds
RESCUE_CONF_MIN     = 0.04   # Min conf for rescue (dark scenes very low conf)
RESCUE_CHAIR_NEAR   = 2      # Min chairs nearby to rescue a weak table


class DetectionPostProcessor:
    """
    Converts detector output into enriched table dicts.

    Constructor args:
      image          Original (unpreprocessed) image (BGR numpy array).
      detector_data  Dict returned by SmartDetector.process_image().
    """

    def __init__(self, image, detector_data):
        self.image       = image
        self.results     = detector_data.get("yolo_results",   None)
        self.roi_polys   = detector_data.get("roi_polygons",   {})
        self.sam_masks   = detector_data.get("sam_masks",      None)
        self.has_seg     = detector_data.get("has_seg_masks",  False)
        self.mode        = detector_data.get("detection_mode", "smart")
        self.warp_matrix = detector_data.get("warp_matrix",   None)

        self.height, self.width = image.shape[:2]

    # ─── Main entry point ──────────────────────────────────────────────────────

    def process(self):
        if not self.results or len(self.results[0].boxes) == 0:
            logger.info("[POST] No YOLO boxes — nothing to process.")
            return []

        raw_tables, chairs = self._parse_boxes()
        logger.info(
            f"[POST] Parsed: {len(raw_tables)} table candidates, "
            f"{len(chairs)} chair candidates"
        )

        nms_tables = self.apply_iou_nms(raw_tables)
        logger.info(f"[POST] After IoU-NMS: {len(nms_tables)} tables")

        cleaned, rejected = self.apply_dynamic_threshold(nms_tables)
        logger.info(
            f"[POST] After dynamic threshold: {len(cleaned)} accepted, "
            f"{len(rejected)} rejected"
        )

        rescued = self._rescue_plausible_tables(rejected, chairs)
        if rescued:
            logger.info(f"[POST] Rescue pass recovered {len(rescued)} table(s)")
        cleaned.extend(rescued)

        final = []
        label_positions = []

        for i, t in enumerate(cleaned):
            polygon, poly_src  = self._extract_polygon(t)
            shape, shape_conf  = self._classify_shape(t, polygon)
            seats, seat_conf   = self.estimate_seats_quadrants(t, shape, chairs)
            conf               = self.recalibrate_confidence(
                                     t['conf'], shape_conf, seat_conf, self.has_seg
                                 )

            w_pct    = t['w'] / self.width  * 100
            h_pct    = t['h'] / self.height * 100
            area_pct = w_pct * h_pct
            distant  = area_pct < DISTANT_AREA_PCT

            cx_raw = int(t['cx'])
            cy_raw = int(t['cy'])
            cx, cy = self._nudge_label(cx_raw, cy_raw, label_positions)
            label_positions.append((cx, cy))

            logger.info(
                f"[POST] T{i+1}: raw_conf={t['conf']:.2f} area={area_pct:.1f}% "
                f"shape={shape} seats={seats} poly_src={poly_src} "
                f"final_conf={conf:.2f} distant={distant}"
            )

            final.append({
                # Core API contract
                "label":          f"T{i + 1}",
                "x":              round(t['x1'] / self.width  * 100, 2),
                "y":              round(t['y1'] / self.height * 100, 2),
                "width":          round(w_pct, 2),
                "height":         round(h_pct, 2),
                "shape":          shape,
                "seats":          seats,
                "confidence":     round(conf, 2),
                # Polygon overlay
                "polygon":        polygon,
                "polygon_source": poly_src,
                # Renderer hints
                "distant":        distant,
                "area_pct":       round(area_pct, 2),
                # Label centroid (nudged)
                "label_cx":       cx,
                "label_cy":       cy,
            })

        # ─── Stage 4: Normalization & Standardization (Production Pass) ──────
        if final:
            final = self.cluster_boxes(final)
            final = self.normalize_boxes(final)
            final = self.apply_constraints(final)
            
            # Requirement 4: Filter low confidence (<0.5)
            final = [t for t in final if t['confidence'] >= 0.5]
            
            # Re-align to grid for visual consistency
            final = self.align_to_grid(final)
            
            # Re-index labels after filtering
            for i, t in enumerate(final):
                t['label'] = f"T{i+1}"

        logger.info(f"[POST] Final tables accepted: {len(final)}")
        return final

    # ─── Size Normalization & Clustering ──────────────────────────────────────

    def cluster_boxes(self, tables):
        """Groups tables into small, medium, and large categories based on area."""
        for t in tables:
            area = t['area_pct']
            if area < 6.0:
                t['size_cat'] = 'small'
            elif area < 15.0:
                t['size_cat'] = 'medium'
            else:
                t['size_cat'] = 'large'
        return tables

    def normalize_boxes(self, tables):
        """Standardizes sizes within each category while preserving centers."""
        cats = ['small', 'medium', 'large']
        for cat in cats:
            group = [t for t in tables if t.get('size_cat') == cat]
            if not group: continue
            
            avg_w = sum(t['width'] for t in group) / len(group)
            avg_h = sum(t['height'] for t in group) / len(group)
            
            for t in group:
                # Keep center
                cx = t['x'] + t['width'] / 2
                cy = t['y'] + t['height'] / 2
                
                t['width']  = avg_w
                t['height'] = avg_h
                
                # Adjust top-left
                t['x'] = cx - avg_w / 2
                t['y'] = cy - avg_h / 2
        return tables

    def apply_constraints(self, tables):
        """Clamps width and height to reasonable ranges."""
        for t in tables:
            cat = t.get('size_cat', 'medium')
            if cat == 'small':
                t['width']  = np.clip(t['width'], 4.5, 6.5)
                t['height'] = np.clip(t['height'], 4.5, 6.5)
            elif cat == 'medium':
                t['width']  = np.clip(t['width'], 8.5, 11.5)
                t['height'] = np.clip(t['height'], 8.5, 11.5)
            else:
                t['width']  = np.clip(t['width'], 14.0, 25.0)
                t['height'] = np.clip(t['height'], 10.0, 18.0)
        return tables

    def align_to_grid(self, tables, grid_size=0.5):
        """Nudges positions to a virtual grid for visual order."""
        for t in tables:
            t['x'] = round(round(t['x'] / grid_size) * grid_size, 2)
            t['y'] = round(round(t['y'] / grid_size) * grid_size, 2)
            t['width'] = round(round(t['width'] / grid_size) * grid_size, 2)
            t['height'] = round(round(t['height'] / grid_size) * grid_size, 2)
        return tables

    # ─── Box parsing ──────────────────────────────────────────────────────────

    def _parse_boxes(self):
        from django.conf import settings
        chair_classes = getattr(settings, 'TABLE_CHAIR_CLASSES', None)

        tables, chairs = [], []
        total    = len(self.results[0].boxes)
        tiny_skp = 0
        sane_rej = 0

        for idx, box in enumerate(self.results[0].boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf   = float(box.conf[0])
            cls_id = int(box.cls[0])
            w_px   = x2 - x1
            h_px   = y2 - y1

            # ── Hard size filter ──────────────────────────────────────────────
            area_pct = (w_px / self.width * 100) * (h_px / self.height * 100)
            if area_pct < MIN_TABLE_AREA_PCT:
                tiny_skp += 1
                logger.debug(
                    f"[POST] Skipping box {idx}: area={area_pct:.2f}%<{MIN_TABLE_AREA_PCT}%"
                )
                continue

            # ── Sanity: aspect ratio ──────────────────────────────────────────
            asp  = w_px / max(h_px, 1)
            cy_n = (y1 + h_px / 2) / self.height

            if asp < SANE_ASP_MIN or asp > SANE_ASP_MAX:
                sane_rej += 1
                logger.debug(
                    f"[POST] Sanity-reject box {idx}: asp={asp:.2f}"
                )
                continue

            # ── Ceiling heuristic ─────────────────────────────────────────────
            if cy_n < CEILING_Y_THRESHOLD and asp <= CEILING_ASP_MAX:
                sane_rej += 1
                logger.debug(
                    f"[POST] Ceiling-reject box {idx}: cy_n={cy_n:.2f} asp={asp:.2f}"
                )
                continue

            det = {
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'w':  w_px, 'h': h_px,
                'cx': x1 + w_px / 2, 'cy': y1 + h_px / 2,
                'conf': conf, 'cls': cls_id,
                'box_idx': idx,
            }

            if chair_classes and cls_id in chair_classes:
                chairs.append(det)
            else:
                tables.append(det)

        logger.info(
            f"[POST] Box parse: total={total} tiny_skipped={tiny_skp} "
            f"sanity_rejected={sane_rej} tables={len(tables)} chairs={len(chairs)}"
        )
        return tables, chairs

    # ─── Polygon extraction ───────────────────────────────────────────────────

    def _extract_polygon(self, table):
        idx = table.get('box_idx', -1)
        if self.mode != 'fast' and idx in self.roi_polys:
            roi_entry = self.roi_polys[idx]
            poly   = roi_entry.get('polygon')
            source = roi_entry.get('source', 'contour')
            if poly and len(poly) >= 3:
                return poly, source
        return self._poly_from_box(table), 'box'

    def _poly_from_box(self, table):
        x1, y1, x2, y2 = table['x1'], table['y1'], table['x2'], table['y2']
        return [
            [round(x1 / self.width  * 100, 3), round(y1 / self.height * 100, 3)],
            [round(x2 / self.width  * 100, 3), round(y1 / self.height * 100, 3)],
            [round(x2 / self.width  * 100, 3), round(y2 / self.height * 100, 3)],
            [round(x1 / self.width  * 100, 3), round(y2 / self.height * 100, 3)],
        ]

    # ─── Shape classification ─────────────────────────────────────────────────

    def _classify_shape(self, table, polygon):
        w, h = table['w'], table['h']
        asp = w / h if h > 0 else 1.0

        if polygon and len(polygon) >= 3:
            n   = len(polygon)
            pts = np.array(polygon, dtype=np.float32)
            cnt_pts = pts.reshape(-1, 1, 2).astype(np.int32)
            area    = float(cv2.contourArea(cnt_pts))
            peri    = float(cv2.arcLength(cnt_pts, True))
            circ    = (4 * np.pi * area / (peri * peri)) if peri > 0 else 0.0

            fill_q     = min(0.95, area / max(1, (w / self.width * 100) *
                                               (h / self.height * 100)) * 1.5)
            shape_conf = min(0.92, fill_q)

            if circ >= CIRCULARITY_ROUND:
                return 'round', min(0.97, shape_conf * 1.1)
            if n >= 8:
                return 'round', min(0.94, shape_conf)
            if n == 4 and 0.80 <= asp <= 1.20:
                return 'square', shape_conf
            if n == 4:
                return 'rectangular', shape_conf
            if n in (5, 6, 7):
                return 'polygon', min(0.88, shape_conf)
            return 'rectangular', 0.65

        return self._aspect_shape(asp)

    def _aspect_shape(self, asp):
        if 0.85 <= asp <= 1.15:
            return 'square', 0.50
        return 'rectangular', 0.50

    # ─── Label nudge (anti-overlap) ────────────────────────────────────────────

    def _nudge_label(self, cx, cy, existing, min_dist=55, nudge=28):
        offsets = [
            (0, 0), (nudge, 0), (0, nudge), (-nudge, 0), (0, -nudge),
            (nudge, nudge), (-nudge, nudge), (nudge, -nudge), (-nudge, -nudge),
            (nudge*2, 0), (0, nudge*2), (-nudge*2, 0), (0, -nudge*2),
        ]
        for dx, dy in offsets:
            cx2, cy2 = cx + dx, cy + dy
            if all(np.hypot(cx2 - ex, cy2 - ey) >= min_dist for ex, ey in existing):
                return cx2, cy2
        return cx, cy

    # ─── IoU NMS ──────────────────────────────────────────────────────────────

    def apply_iou_nms(self, tables):
        if not tables:
            return []
        tables = sorted(tables, key=lambda x: x['conf'], reverse=True)
        keep   = []
        for t1 in tables:
            discard = False
            for t2 in keep:
                ix    = max(0, min(t1['x2'], t2['x2']) - max(t1['x1'], t2['x1']))
                iy    = max(0, min(t1['y2'], t2['y2']) - max(t1['y1'], t2['y1']))
                inter = ix * iy
                union = t1['w'] * t1['h'] + t2['w'] * t2['h'] - inter
                iou   = inter / union if union > 0 else 0
                # Also suppress if one box is almost entirely inside another
                if iou > 0.45 or (inter / (t1['w'] * t1['h'] + 1e-5) > 0.70):
                    discard = True
                    break
            if not discard:
                keep.append(t1)
        return keep

    # ─── Dynamic threshold ─────────────────────────────────────────────────────

    def apply_dynamic_threshold(self, tables):
        if not tables:
            return [], []
        avg = sum(t['conf'] for t in tables) / len(tables)
        # Very low floor important for dark nightclub scenes where all confidence values are low
        # e.g. if avg=0.08, thr=max(0.03, 0.08*0.45) = 0.036 → accepts nearly all
        thr = max(0.03, avg * 0.45)
        accepted = [t for t in tables if t['conf'] >= thr]
        rejected = [t for t in tables if t['conf'] <  thr]
        logger.info(
            f"[POST] Dynamic threshold: avg={avg:.2f} thr={thr:.2f} "
            f"accepted={len(accepted)}/{len(tables)}"
        )
        return accepted, rejected

    # ─── Rescue pass ──────────────────────────────────────────────────────────

    def _rescue_plausible_tables(self, rejected, chairs):
        """
        Rescue discarded boxes that are geometrically plausible.
        Relaxed for nightclub/lounge scenes where confidence is inherently lower.
        """
        rescued = []
        for t in rejected:
            w_pct = t['w'] / self.width  * 100
            h_pct = t['h'] / self.height * 100
            area  = w_pct * h_pct
            asp   = t['w'] / max(t['h'], 1)

            # Geometric sanity + min confidence
            if (MIN_TABLE_AREA_PCT <= area <= 55.0
                    and SANE_ASP_MIN <= asp <= SANE_ASP_MAX
                    and t['conf'] >= RESCUE_CONF_MIN):
                rescued.append(t)
                continue

            # Chair-proximity: weak detection near 2+ chairs is likely a table
            if t['conf'] >= 0.03 and chairs:
                nearby = sum(
                    1 for c in chairs
                    if np.hypot(t['cx'] - c['cx'], t['cy'] - c['cy'])
                       < max(t['w'], t['h']) * 1.0   # wider search radius
                )
                if nearby >= RESCUE_CHAIR_NEAR:
                    rescued.append(t)

        return rescued

    # ─── Seat estimation ──────────────────────────────────────────────────────

    def estimate_seats_quadrants(self, table, shape, chairs):
        tcx, tcy  = table['cx'], table['cy']
        radius    = max(table['w'], table['h']) * 0.75   # slightly wider radius
        quadrants = set()
        n_chairs  = 0

        for c in chairs:
            dist = np.hypot(tcx - c['cx'], tcy - c['cy'])
            if dist < radius:
                n_chairs += 1
                ang = np.degrees(np.arctan2(c['cy'] - tcy, c['cx'] - tcx))
                if   -45 < ang <=  45:  quadrants.add('R')
                elif  45 < ang <= 135:  quadrants.add('B')
                elif -135< ang <= -45:  quadrants.add('T')
                else:                   quadrants.add('L')

        detected  = max(n_chairs, len(quadrants))
        seat_conf = 0.8 if detected > 0 else 0.3
        if detected > 0:
            return detected, seat_conf

        area_pct = (table['w'] / self.width * 100) * (table['h'] / self.height * 100)
        if shape == 'round':
            seats = 2 if area_pct < 5.0 else (4 if area_pct < 12.0 else 6)
        elif shape == 'square':
            seats = 2 if area_pct < 5.0 else 4
        else:
            seats = 4 if area_pct < 8.0 else (6 if area_pct < 20.0 else 8)
        return seats, seat_conf

    # ─── Confidence recalibration ──────────────────────────────────────────────

    def recalibrate_confidence(self, yolo_c, shape_c, seat_c, has_masks):
        base       = yolo_c * 0.52 + shape_c * 0.33
        seat_bonus = 0.10 * max(0.0, seat_c - 0.5) / 0.5
        mask_bonus = 0.05 if has_masks else 0.0
        return min(0.99, base + seat_bonus + mask_bonus)
