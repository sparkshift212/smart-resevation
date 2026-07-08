"""
Modular detection pipeline components.
"""
import threading
import logging
import time
from ultralytics import YOLO
from django.conf import settings

logger = logging.getLogger("integration")

class SimpleYoloDetector:
    """
    Simplified YOLO detector that returns raw boxes.
    """
    _model = None
    _lock = threading.Lock()

    def __init__(self):
        self._get_model()

    def _get_model(self):
        if self.__class__._model is not None:
            return self.__class__._model
        
        model_path = getattr(settings, 'TABLE_DETECTION_MODEL', 'yolov8s.pt')
        with self._lock:
            if self.__class__._model is None:
                try:
                    self.__class__._model = YOLO(str(model_path))
                    logger.info(f"[YOLO] Loaded model: {model_path}")
                except Exception as e:
                    logger.error(f"[YOLO] Failed to load model {model_path}: {e}")
                    self.__class__._model = YOLO('yolov8s.pt')
        return self.__class__._model

    def detect(self, image):
        model = self._get_model()
        conf = float(getattr(settings, 'TABLE_DETECTION_CONFIDENCE', 0.1))
        
        print("🚀 YOLO START")
        t0 = time.time()
        results = model.predict(image, conf=conf, verbose=False)
        elapsed = int((time.time() - t0) * 1000)
        
        boxes = []
        if results and results[0].boxes:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w = x2 - x1
                h = y2 - y1
                boxes.append({
                    "x": float(x1),
                    "y": float(y1),
                    "w": float(w),
                    "h": float(h),
                    "confidence": float(box.conf[0]),
                    "class_id": int(box.cls[0])
                })
        
        print(f"✅ RAW DETECTIONS: {len(boxes)} (in {elapsed}ms)")
        return boxes

def detect_pipeline(image):
    """
    SIMPLIFIED PIPELINE: Just YOLO.
    """
    detector = SimpleYoloDetector()
    try:
        return detector.detect(image)
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        return []

def run_detection_pipeline(image):
    """
    Enhanced production pipeline: 
    YOLO -> Refined Chair Clustering -> Size Normalization -> Structured Output.
    """
    import numpy as np
    import math
    h_px, w_px = image.shape[:2]
    
    t0 = time.time()
    raw_boxes = detect_pipeline(image)
    
    # 1. Separate detections
    # COCO: 56='chair', 60='dining table'. Custom usually has 0 as 'table'
    CHAIR_IDS = [56] 
    TABLE_IDS = [60, 0] 
    
    chairs = [b for b in raw_boxes if b["class_id"] in CHAIR_IDS]
    yolo_tables = [b for b in raw_boxes if b["class_id"] in TABLE_IDS]
    
    inferred_tables = []
    
    # 2. Refined Clustering Logic
    try:
        if len(chairs) >= 2:
            # Dynamic threshold based on median chair size
            median_chair_w = np.median([c["w"] for c in chairs]) if chairs else 40
            # Chairs for the same table are usually within 2.5-3.0x chair widths
            threshold = median_chair_w * 2.8
            
            visited = set()
            clusters = []
            
            for i in range(len(chairs)):
                if i in visited: continue
                
                cluster = [i]
                visited.add(i)
                queue = [i]
                
                while queue:
                    curr_idx = queue.pop(0)
                    c1 = chairs[curr_idx]
                    for next_idx in range(len(chairs)):
                        if next_idx in visited: continue
                        c2 = chairs[next_idx]
                        dist = math.sqrt((c1["x"]-c2["x"])**2 + (c1["y"]-c2["y"])**2)
                        if dist < threshold:
                            visited.add(next_idx)
                            cluster.append(next_idx)
                            queue.append(next_idx)
                
                if len(cluster) >= 2:
                    clusters.append(cluster)
            
            # Sub-clustering: If a cluster is too large (e.g. > 12 chairs) or too wide, 
            # it might be two adjacent tables merged incorrectly.
            refined_clusters = []
            for cluster in clusters:
                if len(cluster) > 10:
                    # Simple split by mid-point on the longest axis
                    c_chairs = [chairs[idx] for idx in cluster]
                    xs = [c["x"] for c in c_chairs]
                    ys = [c["y"] for c in c_chairs]
                    if (max(xs) - min(xs)) > (max(ys) - min(ys)):
                        mid = (max(xs) + min(xs)) / 2
                        refined_clusters.append([idx for idx in cluster if chairs[idx]["x"] < mid])
                        refined_clusters.append([idx for idx in cluster if chairs[idx]["x"] >= mid])
                    else:
                        mid = (max(ys) + min(ys)) / 2
                        refined_clusters.append([idx for idx in cluster if chairs[idx]["y"] < mid])
                        refined_clusters.append([idx for idx in cluster if chairs[idx]["y"] >= mid])
                else:
                    refined_clusters.append(cluster)

            # Convert clusters to normalized tables
            for cluster in refined_clusters:
                if len(cluster) < 2: continue
                
                cluster_chairs = [chairs[idx] for idx in cluster]
                x_coords = [c["x"] for c in cluster_chairs] + [c["x"] + c["w"] for c in cluster_chairs]
                y_coords = [c["y"] for c in cluster_chairs] + [c["y"] + c["h"] for c in cluster_chairs]
                
                tx1, ty1 = min(x_coords), min(y_coords)
                tx2, ty2 = max(x_coords), max(y_coords)
                raw_w, raw_h = tx2 - tx1, ty2 - ty1
                
                # ─── Table Size Normalization ──────────────────────────────────
                # Use a realistic seat-to-size ratio.
                # Approx 40-60px per seat on the long side.
                n_seats = len(cluster_chairs)
                target_area_px = n_seats * (median_chair_w ** 2) * 1.5
                
                # Maintain aspect ratio but clamp extreme values
                asp = raw_w / max(raw_h, 1)
                if n_seats <= 4:
                    # Square/Round preference
                    norm_w = math.sqrt(target_area_px)
                    norm_h = norm_w
                else:
                    # Rectangular preference
                    norm_w = math.sqrt(target_area_px * max(asp, 1.2))
                    norm_h = target_area_px / norm_w

                # Final Clamping (Max 25% of image side)
                max_side = max(w_px, h_px) * 0.25
                norm_w = min(norm_w, max_side)
                norm_h = min(norm_h, max_side)
                
                # Re-center
                cx, cy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
                
                inferred_tables.append({
                    "x": float(cx - norm_w / 2),
                    "y": float(cy - norm_h / 2),
                    "w": float(norm_w),
                    "h": float(norm_h),
                    "seats": n_seats,
                    "confidence": sum(c["confidence"] for c in cluster_chairs) / len(cluster_chairs)
                })
    except Exception as e:
        logger.error(f"Refined chair inference failed: {e}")
        inferred_tables = []

    # 3. Fallback and Merging
    final_raw = []
    mode = "simple-yolo"
    
    if inferred_tables:
        final_raw = inferred_tables
        mode = "chair-inference"
    else:
        for tb in yolo_tables:
            final_raw.append({
                "x": tb["x"], "y": tb["y"], "w": tb["w"], "h": tb["h"],
                "seats": 4, "confidence": tb["confidence"]
            })
    
    # 4. Final structured output with clean IDs and status
    tables = []
    # Sort by Y then X to have a logical T1, T2 ordering (top-to-bottom, left-to-right)
    final_raw.sort(key=lambda t: (t['y'], t['x']))
    
    for i, b in enumerate(final_raw):
        tables.append({
            "id": f"T{i+1}",
            "label": f"T{i+1}",
            "x": round(b['x'] / w_px * 100, 2),
            "y": round(b['y'] / h_px * 100, 2),
            "width": round(b['w'] / w_px * 100, 2),
            "height": round(b['h'] / h_px * 100, 2),
            "shape": "rectangle" if b.get("seats", 4) > 4 else "square",
            "seats": b.get("seats", 4),
            "status": "available",
            "confidence": round(b['confidence'], 2),
            "polygon": [
                [round(b['x'] / w_px * 100, 3), round(b['y'] / h_px * 100, 3)],
                [round((b['x'] + b['w']) / w_px * 100, 3), round(b['y'] / h_px * 100, 3)],
                [round((b['x'] + b['w']) / w_px * 100, 3), round((b['y'] + b['h']) / h_px * 100, 3)],
                [round(b['x'] / w_px * 100, 3), round((b['y'] + b['h']) / h_px * 100, 3)],
            ]
        })
    
    return {
        "tables": tables,
        "metadata": {
            "total_tables": len(tables),
            "avg_confidence": round(sum(t['confidence'] for t in tables) / len(tables), 2) if tables else 0,
            "processing_time": round(time.time() - t0, 2),
            "mode": mode,
            "chair_count": len(chairs)
        }
    }
