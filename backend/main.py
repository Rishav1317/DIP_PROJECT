"""
FastAPI Backend for Helmet Detection System
============================================
Endpoints:
  GET  /                          → Health check
  POST /api/detect/image          → Upload an image, get annotated result
  GET  /api/stream/video          → MJPEG stream from webcam/video
  GET  /api/detections            → Query detection history from DB
  GET  /api/stats                 → Aggregated stats for dashboard
  WS   /ws/notifications          → WebSocket for real-time violation alerts
"""

import os
import time
import json
import asyncio
import datetime
from typing import List

from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func

from models import init_db, SessionLocal, DetectionRecord
from detector import HelmetDetector

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Helmet Detection API",
    version="2.0.0",
    description="Real-time helmet detection powered by YOLOv10",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global detector (lazy-loaded)
detector: HelmetDetector | None = None

# Connected WebSocket clients for notifications
ws_clients: list[WebSocket] = []

# Main event loop for thread-safe cross-thread broadcasting
main_loop = None

@app.on_event("startup")
async def on_startup():
    global detector, main_loop
    try:
        main_loop = asyncio.get_running_loop()
    except RuntimeError:
        main_loop = asyncio.get_event_loop()
    init_db()
    detector = HelmetDetector()
    print("[API] Helmet Detection API is ready.")


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def health():
    return {"status": "ok", "service": "Helmet Detection API", "version": "2.0.0"}


@app.post("/api/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """Upload an image and receive the annotated JPEG with detections."""
    contents = await file.read()
    jpeg_bytes, records = detector.detect_image_bytes(contents)

    # Save to DB
    db = SessionLocal()
    try:
        for rec in records:
            entry = DetectionRecord(
                timestamp=datetime.datetime.utcnow(),
                object_class=rec["class"],
                confidence=rec["confidence"],
                image_path=file.filename,
            )
            db.add(entry)
        db.commit()
    finally:
        db.close()

    # Broadcast violations via WebSocket
    violations = [r for r in records if "without" in r["class"].lower() or "no" in r["class"].lower()]
    if violations:
        await broadcast_message({
            "type": "violation",
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "violations": violations,
        })

    return StreamingResponse(
        iter([jpeg_bytes]),
        media_type="image/jpeg",
        headers={
            "X-Detections": json.dumps(records),
            "X-Violation-Count": str(len(violations)),
        },
    )


@app.get("/api/stream/video")
def stream_video(source: str = Query("0", description="Video source: 0 for webcam or a file path")):
    """MJPEG stream — connect with an <img> tag or video player."""
    video_source = int(source) if source.isdigit() else source

    def generate():
        last_ws_time = 0
        last_score_time = 0
        for jpeg_bytes, records in detector.stream_video(video_source):
            now = time.time()
            
            # Send live video score every 1 second
            if now - last_score_time > 1 and main_loop:
                helmet_count = sum(1 for r in records if r["class"] == "With Helmet")
                no_helmet_count = sum(1 for r in records if r["class"] == "Without Helmet")
                asyncio.run_coroutine_threadsafe(broadcast_message({
                    "type": "video_score",
                    "helmets": helmet_count,
                    "no_helmets": no_helmet_count
                }), main_loop)
                last_score_time = now

            # Throttled violation alerts (every 5 seconds)
            if now - last_ws_time > 5 and main_loop:
                violations = [r for r in records if "without" in r["class"].lower() or "no" in r["class"].lower()]
                if violations:
                    asyncio.run_coroutine_threadsafe(broadcast_message({
                        "type": "violation",
                        "timestamp": datetime.datetime.utcnow().isoformat(),
                        "violations": violations,
                    }), main_loop)
                    last_ws_time = now

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
            )

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


# Temp directory for uploaded videos
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/api/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """Upload a video file, run detection on every frame, and stream back annotated MJPEG."""
    # Validate file type
    allowed_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv", ".flv"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed_exts:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported video format '{ext}'. Supported: {', '.join(allowed_exts)}"},
        )

    # Save uploaded video to temp file
    import uuid
    temp_filename = f"{uuid.uuid4().hex}{ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_filename)
    try:
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to save upload: {e}"})

    def generate():
        frame_count = 0
        last_score_time = 0
        # Track meaningful stats (not cumulative per-frame counts)
        max_helmets_in_frame = 0       # peak people with helmet in a single frame
        max_no_helmets_in_frame = 0    # peak people without helmet in a single frame
        frames_with_violations = 0     # how many frames had at least 1 violation
        try:
            for jpeg_bytes, records in detector.stream_video(temp_path):
                now = time.time()
                frame_count += 1
                helmet_count = sum(1 for r in records if r["class"] == "With Helmet")
                no_helmet_count = sum(1 for r in records if r["class"] == "Without Helmet")

                # Track peaks (approximates unique people)
                if helmet_count > max_helmets_in_frame:
                    max_helmets_in_frame = helmet_count
                if no_helmet_count > max_no_helmets_in_frame:
                    max_no_helmets_in_frame = no_helmet_count
                if no_helmet_count > 0:
                    frames_with_violations += 1

                # Send CURRENT FRAME counts via WebSocket (not cumulative)
                if now - last_score_time > 0.5 and main_loop:
                    asyncio.run_coroutine_threadsafe(broadcast_message({
                        "type": "video_upload_score",
                        "helmets": helmet_count,
                        "no_helmets": no_helmet_count,
                        "frame": frame_count,
                    }), main_loop)
                    last_score_time = now

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
        finally:
            # Clean up temp file after streaming is done
            try:
                os.remove(temp_path)
            except OSError:
                pass
            # Send final summary with meaningful stats
            if main_loop:
                asyncio.run_coroutine_threadsafe(broadcast_message({
                    "type": "video_upload_done",
                    "max_helmets": max_helmets_in_frame,
                    "max_no_helmets": max_no_helmets_in_frame,
                    "frames_with_violations": frames_with_violations,
                    "total_frames": frame_count,
                }), main_loop)

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/detections")
def get_detections(limit: int = Query(50, ge=1, le=500)):
    """Return the most recent detection records."""
    db = SessionLocal()
    try:
        rows = (
            db.query(DetectionRecord)
            .order_by(DetectionRecord.timestamp.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "object_class": r.object_class,
                "confidence": r.confidence,
                "image_path": r.image_path,
            }
            for r in rows
        ]
    finally:
        db.close()


@app.delete("/api/detections")
def clear_detections():
    """Clear all records from the database."""
    db = SessionLocal()
    try:
        db.query(DetectionRecord).delete()
        db.commit()
        return {"status": "success", "message": "All detection records cleared."}
    except Exception as e:
        db.rollback()
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Training & Evaluation Endpoints
# ---------------------------------------------------------------------------
import subprocess

training_process = None
eval_report = {}

@app.post("/api/train/start")
async def start_training(config: dict):
    """
    Trigger model training. 
    Expects: {api_key, workspace, project, version, epochs}
    """
    global training_process
    if training_process and training_process.poll() is None:
        return {"status": "error", "message": "Training already in progress."}

    cmd = [
        "python", "train.py",
        config.get("api_key", ""),
        config.get("workspace", ""),
        config.get("project", ""),
        str(config.get("version", 1)),
        str(config.get("epochs", 5))
    ]
    
    try:
        training_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return {"status": "success", "message": "Training started in background."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/api/train/status")
def get_train_status():
    if not training_process:
        return {"status": "idle"}
    
    retcode = training_process.poll()
    if retcode is None:
        return {"status": "running"}
    elif retcode == 0:
        return {"status": "completed"}
    else:
        return {"status": "failed", "exit_code": retcode}

@app.post("/api/evaluate")
async def run_evaluation(config: dict):
    """
    Run evaluation on a model.
    Expects: {model_path, data_yaml}
    """
    global eval_report
    cmd = ["python", "evaluate.py", config.get("model_path", "best.pt"), config.get("data_yaml", "")]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            eval_report = json.loads(result.stdout.splitlines()[-1])
            return {"status": "success", "report": eval_report}
        else:
            return {"status": "error", "message": result.stderr}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/stats")
def get_stats():
    """Aggregated statistics for the analytics dashboard."""
    db = SessionLocal()
    try:
        total = db.query(func.count(DetectionRecord.id)).scalar() or 0
        helmet_count = (
            db.query(func.count(DetectionRecord.id))
            .filter((DetectionRecord.object_class.ilike("%with helmet%")) | (DetectionRecord.object_class == "Helmet"))
            .scalar() or 0
        )
        no_helmet_count = (
            db.query(func.count(DetectionRecord.id))
            .filter((DetectionRecord.object_class.ilike("%without helmet%")) | (DetectionRecord.object_class == "No Helmet"))
            .scalar() or 0
        )

        # Hourly breakdown (last 24 h)
        now = datetime.datetime.utcnow()
        hours_ago_24 = now - datetime.timedelta(hours=24)
        hourly_rows = (
            db.query(
                func.strftime("%H", DetectionRecord.timestamp).label("hour"),
                func.count(DetectionRecord.id).label("count"),
            )
            .filter(DetectionRecord.timestamp >= hours_ago_24)
            .group_by("hour")
            .all()
        )
        hourly = {row.hour: row.count for row in hourly_rows}

        return {
            "total_detections": total,
            "with_helmet": helmet_count,
            "without_helmet": no_helmet_count,
            "compliance_rate": round(helmet_count / total * 100, 1) if total else 0,
            "hourly_breakdown": hourly,
        }
    finally:
        db.close()


# ---------------------------------------------------------------------------
# WebSocket — real-time violation notifications
# ---------------------------------------------------------------------------

@app.websocket("/ws/notifications")
async def ws_notifications(websocket: WebSocket):
    await websocket.accept()
    ws_clients.append(websocket)
    try:
        while True:
            # Keep alive — client can also send pings
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_clients.remove(websocket)


async def broadcast_message(message: dict):
    """Push JSON object to every connected WebSocket client."""
    payload = json.dumps(message)
    disconnected = []
    for ws in ws_clients:
        try:
            await ws.send_text(payload)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        ws_clients.remove(ws)


# ---------------------------------------------------------------------------
# Run with: python -m uvicorn main:app --reload --port 8000
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
