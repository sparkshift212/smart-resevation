"""
ai_detection.py  —  Smart Reserve AI Detection Entrypoint  v2.0
================================================================
Orchestrates the full two-stage hybrid pipeline:
  1. Decode image
  2. SmartDetector: YOLO (Stage 1) + ROI refinement (Stage 2)
  3. DetectionPostProcessor: polygon selection, shape, seats, NMS
  4. FloorplanGenerator: premium tabletop overlay render
  5. Debug artefacts + timing metrics

Model is loaded ONCE at module import (singleton in detection.py).
All requests reuse the same model instance.
"""

import cv2
import numpy as np
import time
import os
import uuid
import logging

from django.conf import settings

from .detection import SmartDetector
from .postprocessing import DetectionPostProcessor
from .floorplan import FloorplanGenerator

logger = logging.getLogger('integration')


# ─── Singleton instances (preloaded once at startup) ─────────────────────────

_model_path = getattr(settings, 'TABLE_DETECTION_MODEL', 'yolov8s.pt')
_conf       = getattr(settings, 'TABLE_DETECTION_CONFIDENCE', 0.10)
_classes    = getattr(settings, 'TABLE_DETECTION_CLASSES', 'None (all)')
_mode       = getattr(settings, 'AI_DETECTION_MODE', 'smart')

logger.info(f"[STARTUP] TABLE_DETECTION_MODEL       = {_model_path}")
logger.info(f"[STARTUP] TABLE_DETECTION_CONFIDENCE  = {_conf}")
logger.info(f"[STARTUP] TABLE_DETECTION_CLASSES     = {_classes}")
logger.info(f"[STARTUP] AI_DETECTION_MODE           = {_mode}")
logger.info(f"[STARTUP] AI_AUGMENTED_PASS           = {getattr(settings, 'AI_AUGMENTED_PASS', True)}")
logger.info(f"[STARTUP] AI_DENOISE                  = {getattr(settings, 'AI_DENOISE', True)}")

detector      = SmartDetector()   # triggers YoloTableDetector singleton load
floorplan_gen = FloorplanGenerator()


# ─── Async wrappers ───────────────────────────────────────────────────────────

async def detect_tables_from_image_async(image_file):
    """Non-blocking async wrapper for Django async views."""
    from asgiref.sync import sync_to_async
    return await sync_to_async(detect_tables_from_image)(image_file)


async def detect_tables_batch_async(image_files):
    """Batch processing — queues multiple images asynchronously."""
    from asgiref.sync import sync_to_async
    return [
        await sync_to_async(detect_tables_from_image)(f)
        for f in image_files
    ]


# ─── Main pipeline ────────────────────────────────────────────────────────────

def detect_tables_from_image(image_file):
    """
    Production-grade two-stage AI table detection.

    Returns dict with:
      tables          list of table dicts (API contract unchanged)
      floorplan_image media URL for the rendered overlay image
      metadata        timing, counts, confidence, mode info
    """
    t_total = time.time()

    # ── 1. Decode ─────────────────────────────────────────────────────────────
    image_file.seek(0)
    file_bytes = np.frombuffer(image_file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        logger.error("[PIPELINE] Failed to decode image.")
        return _empty_response()

    h, w = image.shape[:2]
    logger.info(f"[PIPELINE] Image decoded: {w}×{h}px")

    # ── 2. Two-stage detection ────────────────────────────────────────────────
    mode = getattr(settings, 'AI_DETECTION_MODE', 'smart')
    logger.info(f"[PIPELINE] Mode='{mode}'")

    t_detect = time.time()
    results  = detector.process_image(image, mode=mode)
    t_detect = round((time.time() - t_detect) * 1000)

    # ── 3. Post-processing ────────────────────────────────────────────────────
    t_post      = time.time()
    post        = DetectionPostProcessor(image, results)
    final_tables= post.process()
    t_post      = round((time.time() - t_post) * 1000)

    # ── 4. Floorplan render ───────────────────────────────────────────────────
    t_render  = time.time()
    plan_url  = floorplan_gen.draw_premium_floorplan(image, final_tables)
    t_render  = round((time.time() - t_render) * 1000)

    # ── 5. Debug artefacts ────────────────────────────────────────────────────
    if getattr(settings, 'DEBUG_AI_DETECTION', False):
        _save_debug(image, results, final_tables)

    # ── 6. Metadata ───────────────────────────────────────────────────────────
    n          = len(final_tables)
    avg_conf   = round(sum(t['confidence'] for t in final_tables) / n, 2) if n else 0
    proc_time  = round(time.time() - t_total, 2)

    roi_refined = sum(
        1 for t in final_tables
        if t.get('polygon_source') in ('contour', 'ellipse')
    )

    logger.info(
        f"[PIPELINE] Done | tables={n} avg_conf={avg_conf} "
        f"roi_refined={roi_refined}/{n} "
        f"detect={t_detect}ms post={t_post}ms render={t_render}ms "
        f"total={proc_time}s"
    )

    image_file.seek(0)

    # Pull per-stage timings from detector
    det_timings = results.get('timings', {})

    return {
        "tables":          final_tables,
        "floorplan_image": plan_url,
        "metadata": {
            "total_tables":     n,
            "avg_confidence":   avg_conf,
            "processing_time":  proc_time,
            "mode":             mode,
            "roi_refined":      roi_refined,
            "timing_ms": {
                "preprocess":   det_timings.get('preprocess', 0),
                "detection":    det_timings.get('yolo', t_detect),
                "aug":          det_timings.get('aug', 0),
                "roi":          det_timings.get('roi', 0),
                "postprocess":  t_post,
                "render":       t_render,
            },
        },
    }


# ─── Debug helpers ────────────────────────────────────────────────────────────

def _save_debug(image, results, final_tables):
    """Saves raw YOLO boxes + input image + perspective warp to media/debug_ai/."""
    debug_dir = os.path.join(settings.MEDIA_ROOT, 'debug_ai')
    os.makedirs(debug_dir, exist_ok=True)
    uid = uuid.uuid4().hex[:6]

    # Warped perspective view
    if results.get("warped_image") is not None:
        cv2.imwrite(
            os.path.join(debug_dir, f"{uid}_perspective.jpg"),
            results["warped_image"]
        )

    # Raw YOLO boxes
    raw_dbg  = image.copy()
    yolo_res = results.get("yolo_results")
    if yolo_res and len(yolo_res[0].boxes) > 0:
        for box in yolo_res[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            conf   = float(box.conf[0])
            cls_id = int(box.cls[0])
            cv2.rectangle(raw_dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(raw_dbg, f"cls{cls_id} {conf:.2f}",
                        (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1)

    # ROI refinement outlines
    roi_polys = results.get("roi_polygons", {})
    for idx, roi in roi_polys.items():
        poly = roi.get('polygon', [])
        if poly:
            pts = np.array(
                [[int(p[0]/100*image.shape[1]), int(p[1]/100*image.shape[0])]
                 for p in poly], dtype=np.int32
            )
            cv2.polylines(raw_dbg, [pts], True, (0, 200, 255), 2, lineType=cv2.LINE_AA)

    cv2.imwrite(os.path.join(debug_dir, f"{uid}_raw_boxes.jpg"), raw_dbg)
    cv2.imwrite(os.path.join(debug_dir, f"{uid}_input.jpg"), image)
    logger.info(f"[DEBUG] Artefacts saved: {debug_dir}/{uid}_*.jpg")


def _empty_response():
    return {
        "tables":          [],
        "floorplan_image": None,
        "metadata": {
            "total_tables":    0,
            "avg_confidence":  0,
            "processing_time": 0,
        },
    }


# ─── Failed-detection collection ─────────────────────────────────────────────

def report_failed_detection(image_file):
    """
    Saves a flagged bad-detection image to ai_training/failed_cases/
    for future model retraining.
    """
    failed_dir = os.path.join(settings.BASE_DIR, 'ai_training', 'failed_cases')
    os.makedirs(failed_dir, exist_ok=True)
    try:
        fid  = uuid.uuid4().hex[:8]
        path = os.path.join(failed_dir, f"failed_{fid}.jpg")
        image_file.seek(0)
        raw   = np.frombuffer(image_file.read(), np.uint8)
        img   = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is not None:
            cv2.imwrite(path, img)
            logger.info(f"[FAILED_CASE] Saved: {path}")
            return True
        logger.warning("[FAILED_CASE] Could not decode image.")
    except Exception as e:
        logger.error(f"[FAILED_CASE] Error: {e}")
    finally:
        image_file.seek(0)
    return False
