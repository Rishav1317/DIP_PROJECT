"""
Helmet Detection Engine using YOLOv10/Ultralytics.
Wraps the YOLO model and provides functions for:
  - Single image detection
  - Video frame-by-frame generator (for streaming)
  - Saving violation records to the database
"""

import cv2
import os
import time
import datetime
import numpy as np
from ultralytics import YOLO
from models import SessionLocal, DetectionRecord
from dotenv import load_dotenv
import requests
import base64
import json

# Load environment variables from .env
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", os.path.join(current_dir, "best.pt"))
CONFIDENCE_THRESHOLD = float(os.environ.get("YOLO_CONFIDENCE", "0.50"))

# Cloud Mode Configuration
USE_ROBOFLOW_CLOUD = os.environ.get("USE_ROBOFLOW_CLOUD", "False").lower() == "true"
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY")
ROBOFLOW_WORKSPACE = os.environ.get("ROBOFLOW_WORKSPACE")
ROBOFLOW_WORKFLOW_ID = os.environ.get("ROBOFLOW_WORKFLOW_ID")

# Local Model Mapping (Fallback)
DEFAULT_CLASS_NAMES = {0: "With Helmet", 1: "Without Helmet"}

# Throttle: avoid writing the same class to DB more than once per N seconds
VIOLATION_COOLDOWN_SECS = 5

# Colors (BGR for OpenCV)
COLOR_HELMET = (0, 220, 100)       # green-ish
COLOR_NO_HELMET = (0, 60, 255)     # red-ish
COLOR_TEXT_BG = (30, 30, 30)


class HelmetDetector:
    """Encapsulates the YOLO model and detection logic."""

    def __init__(self, model_path: str = MODEL_PATH):
        # Local model (primary or fallback)
        if not os.path.exists(model_path) and model_path.endswith("best.pt"):
            print(f"[HelmetDetector] {model_path} not found. Falling back to YOLO11n (latest stable)...")
            model_path = "yolo11n.pt"
            
        print(f"[HelmetDetector] Loading local model from {model_path} …")
        self.model = YOLO(model_path)
        
        try:
            self.class_names = self.model.names
        except Exception:
            self.class_names = DEFAULT_CLASS_NAMES
        
        self._last_violation_time: dict[int, float] = {}

    # ------------------------------------------------------------------
    # Single-image detection
    # ------------------------------------------------------------------
    def detect_image(self, image_path: str) -> tuple[np.ndarray, list[dict]]:
        """Run detection on a single image file. Returns annotated image + records."""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        return self._process_frame(img)

    def detect_image_bytes(self, file_bytes: bytes) -> tuple[bytes, list[dict]]:
        """Run detection on raw image bytes (e.g. from an upload)."""
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode image bytes")
        annotated, records = self._process_frame(img)
        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return jpeg.tobytes(), records

    # ------------------------------------------------------------------
    # Video / webcam generator — yields JPEG bytes per frame
    # ------------------------------------------------------------------
    def stream_video(self, source=0):
        """Generator that yields (jpeg_bytes, records) per frame."""
        # Handle YouTube links
        if isinstance(source, str) and ("youtube.com" in source or "youtu.be" in source):
            try:
                import yt_dlp
                ydl_opts = {"format": "best[ext=mp4]", "quiet": True}
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(source, download=False)
                    source = info['url']
            except ImportError:
                print("[HelmetDetector] yt-dlp not installed, cannot stream YouTube directly. Install with: python -m pip install yt-dlp")
            except Exception as e:
                print(f"[HelmetDetector] Error extracting YouTube URL: {e}")

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, records = self._process_frame(frame)
                # Save violations (throttled)
                self._save_violations(records)
                _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield jpeg.tobytes(), records
        finally:
            cap.release()

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------
    def _process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        raw_detections = []
        
        # --- Attempt Cloud Inference if enabled ---
        if USE_ROBOFLOW_CLOUD and ROBOFLOW_API_KEY:
            try:
                # 1. Encode frame to base64
                _, buffer = cv2.imencode('.jpg', frame)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                
                # 2. Build URL and Payload for Roboflow Workflow
                url = f"https://detect.roboflow.com/{ROBOFLOW_WORKSPACE}/workflows/{ROBOFLOW_WORKFLOW_ID}?api_key={ROBOFLOW_API_KEY}"
                payload = {
                    "inputs": {
                        "image": {
                            "type": "base64",
                            "value": img_base64
                        }
                    }
                }
                
                # 3. Call HTTP API
                resp = requests.post(url, json=payload, timeout=5)
                if resp.status_code == 200:
                    result = resp.json()
                    
                    # Map detections from workflow output
                    preds = []
                    if isinstance(result, list) and len(result) > 0:
                        preds = result[0].get("predictions", [])
                    elif isinstance(result, dict):
                        # Workflows often wrap results in 'outputs' or return directly
                        preds = result.get("predictions", [])
                        if not preds and "outputs" in result:
                            # Try to find 'predictions' in any of the output blocks
                            for out in result["outputs"]:
                                if "predictions" in out:
                                    preds = out["predictions"]
                                    break
                    
                    for p in preds:
                        w, h = p["width"], p["height"]
                        x1 = int(p["x"] - w / 2)
                        y1 = int(p["y"] - h / 2)
                        x2 = x1 + int(w)
                        y2 = y1 + int(h)
                        conf = round(p["confidence"], 2)
                        label = p["class"]
                        
                        label_lower = label.lower()
                        final_label = "Without Helmet" if any(x in label_lower for x in ["without", "no", "head"]) else \
                                      "With Helmet" if any(x in label_lower for x in ["helmet", "hard-hat"]) else \
                                      label.capitalize()
                        
                        raw_detections.append({
                            "bbox": [x1, y1, x2, y2],
                            "conf": conf,
                            "label": final_label,
                            "cls_id": p.get("class_id", 0)
                        })
                else:
                    print(f"[HelmetDetector CLOUD ERROR] API Status {resp.status_code}: {resp.text}")
            except Exception as e:
                print(f"[HelmetDetector CLOUD ERROR] {e}. Falling back to local model.")

        # --- Local Fallback if cloud failed or disabled ---
        if not raw_detections:
            results = self.model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = round(float(box.conf[0]), 2)
                    cls_id = int(box.cls[0])
                    label = self.class_names.get(cls_id, f"class_{cls_id}")
                    
                    label_lower = label.lower()
                    final_label = "Without Helmet" if any(x in label_lower for x in ["without", "no", "head"]) else \
                                  "With Helmet" if any(x in label_lower for x in ["helmet", "hard-hat"]) else \
                                  label.capitalize()
                    
                    raw_detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "conf": conf,
                        "label": final_label,
                        "cls_id": cls_id
                    })

        # --- Deduplication (Simple NMS) ---
        def get_iou(boxA, boxB):
            xA = max(boxA[0], boxB[0])
            yA = max(boxA[1], boxB[1])
            xB = min(boxA[2], boxB[2])
            yB = min(boxA[3], boxB[3])
            interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
            boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
            boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
            return interArea / float(boxAArea + boxBArea - interArea)

        raw_detections.sort(key=lambda x: x["conf"], reverse=True)
        final_detections = []
        for det in raw_detections:
            keep = True
            for f in final_detections:
                if get_iou(det["bbox"], f["bbox"]) > 0.5: # Overlap threshold
                    keep = False
                    break
            if keep:
                final_detections.append(det)

        # --- Draw and Record ---
        records: list[dict] = []
        for det in final_detections:
            x1, y1, x2, y2 = det["bbox"]
            label = det["label"]
            conf = det["conf"]
            color = COLOR_NO_HELMET if label == "Without Helmet" else COLOR_HELMET

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            records.append({
                "class": label,
                "confidence": conf,
                "bbox": det["bbox"],
                "cls_id": det["cls_id"],
            })

        # --- Draw Video Score (Real-time Stats) on the frame ---
        helmet_count = sum(1 for r in records if r["class"] == "With Helmet")
        no_helmet_count = sum(1 for r in records if r["class"] == "Without Helmet")
        
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        score_text = f"LIVE SCORE | Helmets: {helmet_count} | Without Helmets: {no_helmet_count}"
        cv2.putText(frame, score_text, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2, cv2.LINE_AA)

        return frame, records

    # ------------------------------------------------------------------
    # DB persistence (throttled)
    # ------------------------------------------------------------------
    def _save_violations(self, records: list[dict]):
        now = time.time()
        db = SessionLocal()
        try:
            for rec in records:
                cls_id = rec["cls_id"]
                # Only store if cooldown elapsed
                last = self._last_violation_time.get(cls_id, 0)
                if now - last >= VIOLATION_COOLDOWN_SECS:
                    entry = DetectionRecord(
                        timestamp=datetime.datetime.utcnow(),
                        object_class=rec["class"],
                        confidence=rec["confidence"],
                        image_path=None,
                    )
                    db.add(entry)
                    self._last_violation_time[cls_id] = now
            db.commit()
        except Exception as exc:
            db.rollback()
            print(f"[DB ERROR] {exc}")
        finally:
            db.close()
