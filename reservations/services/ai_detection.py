"""
Stable AI detection wrapper for the production table pipeline.

The pipeline is intentionally small:
    preprocess -> detect_chairs -> infer_tables_from_chairs -> postprocess_tables

This module keeps the public API stable for the Django views while making sure
every failure path returns a valid JSON-serializable payload.
"""

import copy
import hashlib
import logging
import os
import time
import uuid

import cv2
import numpy as np
from django.conf import settings
from django.core.cache import cache

from .floorplan import FloorplanGenerator
from .table_pipeline import run_detection_pipeline


logger = logging.getLogger("integration")

floorplan_gen = FloorplanGenerator()

logger.info("[STARTUP] AI_PIPELINE = simple_yolo_v1")


async def detect_tables_from_image_async(image_file):
    """Non-blocking async wrapper for Django async views."""
    from asgiref.sync import sync_to_async

    return await sync_to_async(detect_tables_from_image)(image_file)


async def detect_tables_batch_async(image_files):
    """Process multiple images asynchronously while reusing the same wrapper."""
    from asgiref.sync import sync_to_async

    return [await sync_to_async(detect_tables_from_image)(image_file) for image_file in image_files]


def detect_tables_from_image(image_file):
    """
    Decode an uploaded image, run the modular detection pipeline, and return a
    stable response body.
    """
    image_bytes = _read_image_bytes(image_file)
    return detect_tables_from_bytes(image_bytes)


def detect_tables_from_bytes(image_bytes):
    """
    Run detection from raw bytes so callers can avoid multiple reads of the
    uploaded file object.
    """
    started_at = time.time()
    if not image_bytes:
        logger.error("[PIPELINE] Empty image payload")
        return _empty_response(processing_time=round(time.time() - started_at, 2))

    cache_lookup_started_at = time.time()
    cache_key = _cache_key(image_bytes)
    cached_result = cache.get(cache_key)
    cache_lookup_ms = int(round((time.time() - cache_lookup_started_at) * 1000))
    if cached_result is not None:
        result = copy.deepcopy(cached_result)
        metadata = _normalize_metadata(
            metadata=result.get("metadata"),
            processing_time=round(time.time() - started_at, 4),
            cache_hit=True,
        )
        metadata["timing_ms"]["cache_lookup"] = cache_lookup_ms
        result["metadata"] = metadata
        logger.info("[PIPELINE] Cache hit for %s", cache_key)
        return result

    image = _decode_image_bytes(image_bytes)
    if image is None:
        logger.error("[PIPELINE] Failed to decode image")
        return _empty_response(processing_time=round(time.time() - started_at, 2))

    try:
        pipeline_result = run_detection_pipeline(image)
        tables = pipeline_result.get("tables", [])
        metadata = _normalize_metadata(
            metadata=pipeline_result.get("metadata"),
            processing_time=round(time.time() - started_at, 2),
            cache_hit=False,
        )
        metadata["timing_ms"]["cache_lookup"] = cache_lookup_ms

        plan_url = None
        render_started_at = time.time()
        if tables and getattr(settings, "AI_RENDER_FLOORPLAN", True):
            try:
                plan_url = floorplan_gen.draw_premium_floorplan(image, tables)
            except Exception:
                logger.exception("[PIPELINE] Floorplan rendering failed")
        metadata["timing_ms"]["render"] = int(round((time.time() - render_started_at) * 1000)) if tables else 0

        if getattr(settings, "DEBUG_AI_DETECTION", False):
            _save_debug(image, tables)

        response = {
            "tables": tables,
            "floorplan_image": plan_url,
            "metadata": metadata,
        }
        cache.set(cache_key, response, timeout=_cache_timeout())
        return response
    except Exception:
        logger.exception("[PIPELINE] Uncaught detection wrapper error")
        return _empty_response(processing_time=round(time.time() - started_at, 2))


def report_failed_detection(image_file):
    """
    Save a bad-detection sample so it can be inspected or retrained later.
    """
    failed_dir = os.path.join(settings.BASE_DIR, "ai_training", "failed_cases")
    os.makedirs(failed_dir, exist_ok=True)

    try:
        failed_id = uuid.uuid4().hex[:8]
        failed_path = os.path.join(failed_dir, f"failed_{failed_id}.jpg")
        image = _decode_image_bytes(_read_image_bytes(image_file))
        if image is None:
            logger.warning("[FAILED_CASE] Could not decode image")
            return False

        cv2.imwrite(failed_path, image)
        logger.info("[FAILED_CASE] Saved %s", failed_path)
        return True
    except Exception:
        logger.exception("[FAILED_CASE] Could not persist failed sample")
        return False
    finally:
        image_file.seek(0)


def _read_image_bytes(image_file):
    try:
        image_file.seek(0)
        image_bytes = image_file.read()
        image_file.seek(0)
        return image_bytes
    except Exception:
        logger.exception("[PIPELINE] Could not read image bytes")
        try:
            image_file.seek(0)
        except Exception:
            pass
        return b""


def _decode_image_bytes(image_bytes):
    try:
        file_bytes = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception:
        logger.exception("[PIPELINE] Image decode failed")
        return None


def _normalize_metadata(metadata, processing_time, cache_hit=False):
    metadata = metadata or {}
    timing_ms = metadata.get("timing_ms") or {}

    return {
        "total_tables": int(metadata.get("total_tables", 0)),
        "avg_confidence": float(metadata.get("avg_confidence", 0)),
        "processing_time": processing_time,
        "mode": metadata.get("mode", "simple-yolo"),
        "cache_hit": bool(metadata.get("cache_hit")) or cache_hit,
        "yolo_passes": int(metadata.get("yolo_passes", 1)),
        "chair_count": int(metadata.get("chair_count", 0)),
        "cluster_count": int(metadata.get("cluster_count", 0)),
        "roi_refined": int(metadata.get("roi_refined", 0)),
        "timing_ms": {
            "cache_lookup": int(timing_ms.get("cache_lookup", 0)),
            "preprocess": int(timing_ms.get("preprocess", 0)),
            "detection": int(timing_ms.get("detection", 0)),
            "cluster": int(timing_ms.get("cluster", 0)),
            "build": int(timing_ms.get("build", 0)),
            "postprocess": int(timing_ms.get("postprocess", 0)),
            "aug": int(timing_ms.get("aug", 0)),
            "roi": int(timing_ms.get("roi", 0)),
            "render": int(timing_ms.get("render", 0)),
        },
    }


def _save_debug(image, tables):
    """
    Save lightweight debug artifacts without perspective warp or extra model
    outputs. This keeps debugging available without reintroducing instability.
    """
    debug_dir = os.path.join(settings.MEDIA_ROOT, "debug_ai")
    os.makedirs(debug_dir, exist_ok=True)
    debug_id = uuid.uuid4().hex[:6]

    overlay = image.copy()
    for table in tables:
        polygon = table.get("polygon") or []
        if len(polygon) < 3:
            continue

        points = np.array(
            [
                [
                    int(point[0] / 100.0 * image.shape[1]),
                    int(point[1] / 100.0 * image.shape[0]),
                ]
                for point in polygon
            ],
            dtype=np.int32,
        )
        cv2.polylines(overlay, [points], True, (60, 185, 90), 2, lineType=cv2.LINE_AA)
        center_x = int(table.get("label_cx", 0))
        center_y = int(table.get("label_cy", 0))
        cv2.putText(
            overlay,
            table.get("label", "T"),
            (center_x, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    cv2.imwrite(os.path.join(debug_dir, f"{debug_id}_input.jpg"), image)
    cv2.imwrite(os.path.join(debug_dir, f"{debug_id}_tables.jpg"), overlay)


def _empty_response(processing_time=0.0):
    return {
        "tables": [],
        "floorplan_image": None,
        "metadata": {
            "total_tables": 0,
            "avg_confidence": 0.0,
            "processing_time": processing_time,
            "mode": "simple-yolo",
            "cache_hit": False,
            "yolo_passes": 1,
            "chair_count": 0,
            "cluster_count": 0,
            "roi_refined": 0,
            "timing_ms": {
                "cache_lookup": 0,
                "preprocess": 0,
                "detection": 0,
                "cluster": 0,
                "build": 0,
                "postprocess": 0,
                "aug": 0,
                "roi": 0,
                "render": 0,
            },
        },
    }


def _cache_key(image_bytes):
    digest = hashlib.sha256(image_bytes).hexdigest()
    prefix = getattr(settings, "AI_DETECTION_CACHE_PREFIX", "ai-detection")
    return f"{prefix}:{digest}"


def _cache_timeout():
    return int(getattr(settings, "AI_DETECTION_CACHE_TIMEOUT", 300))
