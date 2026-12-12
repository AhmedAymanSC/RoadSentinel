import os
import traceback
import json
import uuid
import time
import ntpath
import threading
from collections import Counter
from datetime import datetime
from typing import Optional, Literal
from pathlib import Path
import cv2
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend.graph import graph
from backend.database import insert_incident, fetch_incidents, get_persistent_stats, get_persistent_logs, increment_scans
from ai.stream_processor import analyze_video_file, generate_live_frames, stop_live_stream

app = FastAPI(title="RoadSentinel Command Center")

UPLOAD_DIR = "uploaded_images"
ANNOTATED_DIR = "frontend/static/annotated"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="frontend/static"), name="frontend/static")
templates = Jinja2Templates(directory="frontend/templates")

SESSION_STATS = get_persistent_stats()
SYNC_LOGS = get_persistent_logs()
HISTORY_DIR = Path("data")
HISTORY_FILE = HISTORY_DIR / "incidents.json"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
MAX_HISTORY = 500
INCIDENT_LOCK = threading.RLock()


def load_incidents() -> list:
    return fetch_incidents()

def _legacy_load_incidents() -> list:
    with INCIDENT_LOCK:
        if not HISTORY_FILE.exists():
            return []
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return []
            return [item for item in data if isinstance(item, dict)]
        except (json.JSONDecodeError, OSError):
            return []


def save_incident(result: dict, source: str, filename: str = "", duration_ms: int = 0):
    if not result.get("incident_detected"):
        return
    with INCIDENT_LOCK:
        incidents = load_incidents()
        detections = result.get("detections", [])
        new_rec = {
            "id": uuid.uuid4().hex,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source": source,
            "filename": filename,
            "incident_type": result.get("incident_type"),
            "confidence": result.get("confidence"),
            "severity": (result.get("severity") or "unavailable").lower(),
            "detections": detections,
            "affected_area_ratio": result.get("impact", {}).get("affected_area_ratio"),
            "duration_ms": duration_ms,
            "mock": bool(result.get("mock", False)),
            "annotated_url": result.get("annotated_url"),
            "telegram_status": result.get("telegram_status", "unknown"),
            "sheets_status": result.get("sheets_status", "unknown"),
            "location": result.get("location", "Unspecified Sector"),
            "n8n_status": result.get("n8n_status", "unknown"),
        }
        insert_incident(new_rec)
        incidents.insert(0, new_rec)
        temp_file = HISTORY_FILE.with_suffix(".json.tmp")
        try:
            temp_file.write_text(
                json.dumps(incidents[:MAX_HISTORY], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_file.replace(HISTORY_FILE)
        except OSError:
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                pass


def record_activity(result: dict, source_label: str = "Scan", filename: str = "", duration_ms: int = 0):
    increment_scans(1)
    SESSION_STATS.update(get_persistent_stats())
    save_incident(result, source_label, filename, duration_ms)
    if result.get("incident_detected"):
        SESSION_STATS["incidents_detected"] += 1
        sev = (result.get("severity") or "").lower()
        if sev == "high":
            SESSION_STATS["high_severity"] += 1
        if result.get("n8n_status") == "success":
            SESSION_STATS["erp_tickets"] += 1
        if result.get("confidence", 0) >= 0.5:
            telegram = result.get("telegram_status", "unknown")
            sheets = result.get("sheets_status", "unknown")
            n8n = result.get("n8n_status", "unknown")
            dispatch_status = "Dispatch status: "
            dispatch_status += f"Telegram {telegram}, Sheets {sheets}, ERP/n8n {n8n}"
            SYNC_LOGS.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "incident_type": result.get("incident_type", "unknown"),
                "confidence": result.get("confidence", 0.0),
                "severity": sev or "medium",
                "status": f"{dispatch_status} ({source_label})"
            })
            del SYNC_LOGS[20:]


def save_annotated_image(image_path: str, detections: list, filename: str) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return ""
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    out_name = f"ann_{filename}"
    out_path = os.path.join(ANNOTATED_DIR, out_name)
    cv2.imwrite(out_path, img)
    return f"/static/annotated/{out_name}"


class SimulationRequest(BaseModel):
    mock_class: Optional[Literal["flood", "fire", "road_collapse", "falling_debris", "industrial_incident"]] = None
    mock_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


def safe_original_name(filename: str, fallback: str) -> str:
    name = ntpath.basename(filename or fallback).replace("\x00", "")
    name = "".join(char if char.isalnum() or char in "._- " else "_" for char in name)
    return name[:120] or fallback


async def save_limited_upload(file: UploadFile, destination: str, max_bytes: int) -> bool:
    total = 0
    with open(destination, "wb") as buffer:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                buffer.close()
                Path(destination).unlink(missing_ok=True)
                return False
            buffer.write(chunk)
    return True


def validate_image(file_path: str) -> bool:
    try:
        with Image.open(file_path) as image:
            image_format = (image.format or "").lower()
            image.verify()
            return image_format in {"jpeg", "png", "webp", "bmp"}
    except (UnidentifiedImageError, OSError, AttributeError):
        return False


# ==================== FRONTEND PAGES (4 PAGES) ====================
@app.get("/", response_class=HTMLResponse)
async def page_overview(request: Request):
    return templates.TemplateResponse(request=request, name="overview.html", context={
        "title": "Command Overview",
        "active_page": "overview",
        "stats": get_persistent_stats(),
        "logs": get_persistent_logs()
    })


@app.get("/live", response_class=HTMLResponse)
async def page_live(request: Request):
    return templates.TemplateResponse(request=request, name="live.html", context={
        "title": "Live Stream Monitor",
        "active_page": "live"
    })


@app.get("/video", response_class=HTMLResponse)
async def page_video(request: Request):
    return templates.TemplateResponse(request=request, name="video.html", context={
        "title": "Video Timeline Scanner",
        "active_page": "video"
    })


@app.get("/image", response_class=HTMLResponse)
async def page_image(request: Request):
    return templates.TemplateResponse(request=request, name="image.html", context={
        "title": "Image Inspector",
        "active_page": "image"
    })


@app.get("/incidents", response_class=HTMLResponse)
async def page_incidents(request: Request):
    incidents = load_incidents()
    return templates.TemplateResponse(request=request, name="incidents.html", context={
        "title": "Incident History",
        "active_page": "incidents",
        "incidents": incidents,
        "health": get_health_status(),
    })


@app.get("/api/incidents")
async def api_incidents():
    return {"incidents": load_incidents()}


@app.get("/api/analytics")
async def api_analytics():
    incidents = load_incidents()
    by_class = Counter(i["incident_type"] for i in incidents if i.get("incident_type"))
    by_severity = Counter(i["severity"] for i in incidents if i.get("severity"))
    by_source = Counter(i["source"] for i in incidents if i.get("source"))
    trend = Counter(i["timestamp"][:10] for i in incidents if i.get("timestamp"))
    return {
        "scope": "persistent",
        "total_incidents": len(incidents),
        "session": SESSION_STATS,
        "by_class": dict(sorted(by_class.items())),
        "by_severity": dict(sorted(by_severity.items())),
        "by_source": dict(sorted(by_source.items())),
        "trend_by_day": dict(sorted(trend.items())),
    }


def get_health_status():
    telegram_configured = bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
    sheets_configured = bool(os.getenv("GOOGLE_SHEET_URL") and os.path.exists("credentials.json"))
    n8n_configured = bool(os.getenv("N8N_WEBHOOK_URL"))
    configured_model = os.getenv("YOLO_MODEL_PATH", "ai/weights/best.pt")
    model_available = os.path.exists(configured_model)
    return {
        "fastapi": "online",
        "model": "online" if model_available else "offline",
        "langgraph": "online" if graph is not None else "offline",
        "telegram": "configured" if telegram_configured else "not_configured",
        "sheets": "configured" if sheets_configured else "not_configured",
        "n8n": "configured" if n8n_configured else "not_configured",
        "camera": "unknown",
    }


@app.get("/api/health")
async def api_health():
    return get_health_status()


# ==================== BACKEND API ENDPOINTS ====================
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    started = time.perf_counter()
    try:
        allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        original_name = safe_original_name(file.filename or "image", "image")
        suffix = Path(original_name).suffix.lower()
        if suffix not in allowed_extensions:
            return JSONResponse(status_code=400, content={"error": "Unsupported image format."})
        safe_name = f"{uuid.uuid4().hex}{suffix}"
        file_path = os.path.join(UPLOAD_DIR, safe_name)
        if not await save_limited_upload(file, file_path, 25 * 1024 * 1024):
            return JSONResponse(status_code=413, content={"error": "Image exceeds the 25 MB upload limit."})
        if not validate_image(file_path):
            Path(file_path).unlink(missing_ok=True)
            return JSONResponse(status_code=400, content={"error": "The uploaded file is not a valid supported image."})

        result = graph.invoke({"image_path": file_path})
        annotated_url = save_annotated_image(file_path, result.get("detections", []), safe_name)
        result["annotated_url"] = annotated_url
        duration_ms = int((time.perf_counter() - started) * 1000)
        result["duration_ms"] = duration_ms

        record_activity(result, source_label="Image", filename=original_name, duration_ms=duration_ms)
        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "Image analysis could not be completed."})


@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    started = time.perf_counter()
    try:
        allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        original_name = safe_original_name(file.filename or "video", "video")
        suffix = Path(original_name).suffix.lower()
        if suffix not in allowed_extensions:
            return JSONResponse(status_code=400, content={"error": "Unsupported video format."})
        safe_name = f"{uuid.uuid4().hex}{suffix}"
        file_path = os.path.join(UPLOAD_DIR, safe_name)
        if not await save_limited_upload(file, file_path, 500 * 1024 * 1024):
            return JSONResponse(status_code=413, content={"error": "Video exceeds the 500 MB upload limit."})
        capture = cv2.VideoCapture(file_path)
        readable, _ = capture.read()
        capture.release()
        if not readable:
            Path(file_path).unlink(missing_ok=True)
            return JSONResponse(status_code=400, content={"error": "The uploaded file is not a readable supported video."})

        summary = analyze_video_file(file_path, sample_fps=1)
        duration_ms = int((time.perf_counter() - started) * 1000)
        summary["duration_ms"] = duration_ms
        increment_scans(summary.get("frames_analyzed", 0))
        SESSION_STATS.update(get_persistent_stats())
        if summary.get("alert_dispatched") and summary.get("timeline"):
            peak = max(summary["timeline"], key=lambda x: x["confidence"])
            SESSION_STATS["incidents_detected"] += 1
            if peak.get("severity") == "high":
                SESSION_STATS["high_severity"] += 1
            save_incident({
                "incident_detected": True,
                "incident_type": peak.get("incident_type"),
                "confidence": peak.get("confidence"),
                "severity": peak.get("severity"),
                "detections": [{
                    "class": peak.get("incident_type"),
                    "confidence": peak.get("confidence"),
                }],
                "impact": {"affected_area_ratio": peak.get("impact_ratio")},
                "duration_ms": duration_ms,
                "telegram_status": "unknown",
                "sheets_status": "unknown",
                "n8n_status": "unknown",
            }, "Video", original_name, duration_ms)
            SYNC_LOGS.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "incident_type": peak.get("incident_type", "unknown"),
                "confidence": peak.get("confidence", 0.0),
                "severity": peak.get("severity", "medium"),
                "status": "Dispatch workflow invoked (Video Peak); external status unavailable"
            })

        return {
            "filename": original_name,
            "analysis": summary
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "Video analysis could not be completed."})


@app.get("/api/live-alert")
def api_live_alert():
    from ai.stream_processor import LIVE_VISUAL_ALARM
    return LIVE_VISUAL_ALARM


@app.get("/video-feed")
def video_feed(source: str = "1", location: str = "Unspecified Sector"):
    return StreamingResponse(
        generate_live_frames(source, location),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/stop-feed")
def stop_feed():
    return stop_live_stream()


@app.post("/roadsentinel")
async def run_simulation(req: SimulationRequest):
    started = time.perf_counter()
    try:
        result = graph.invoke({
            "mock_class": req.mock_class,
            "mock_confidence": req.mock_confidence
        })
        result["duration_ms"] = int((time.perf_counter() - started) * 1000)
        record_activity(result, source_label="Demo Preset", duration_ms=result["duration_ms"])
        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "Simulation could not be completed."})
