import os
import shutil
import traceback
from datetime import datetime
from typing import Optional
import cv2
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend.graph import graph
from ai.stream_processor import analyze_video_file, generate_live_frames

app = FastAPI(title="RoadSentinel Command Center")

UPLOAD_DIR = "uploaded_images"
ANNOTATED_DIR = "frontend/static/annotated"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="frontend/static"), name="frontend/static")
templates = Jinja2Templates(directory="frontend/templates")

SESSION_STATS = {
    "total_scans": 0,
    "incidents_detected": 0,
    "high_severity": 0,
    "erp_tickets": 0,
}
SYNC_LOGS = []


def record_activity(result: dict, source_label: str = "Scan"):
    SESSION_STATS["total_scans"] += 1
    if result.get("incident_detected"):
        SESSION_STATS["incidents_detected"] += 1
        sev = (result.get("severity") or "").lower()
        if sev == "high":
            SESSION_STATS["high_severity"] += 1
        if result.get("confidence", 0) >= 0.5:
            SESSION_STATS["erp_tickets"] += 1
            SYNC_LOGS.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "incident_type": result.get("incident_type", "unknown"),
                "confidence": result.get("confidence", 0.0),
                "severity": sev or "medium",
                "status": f"Telegram Sent + ERPNext Issue Created ({source_label})"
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
    mock_class: Optional[str] = None
    mock_confidence: Optional[float] = None


# ==================== FRONTEND PAGES (4 PAGES) ====================
@app.get("/", response_class=HTMLResponse)
async def page_overview(request: Request):
    return templates.TemplateResponse(request=request, name="overview.html", context={
        "title": "Command Overview",
        "active_page": "overview",
        "stats": SESSION_STATS,
        "logs": SYNC_LOGS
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


# ==================== BACKEND API ENDPOINTS ====================
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = graph.invoke({"image_path": file_path})
        annotated_url = save_annotated_image(file_path, result.get("detections", []), file.filename)
        result["annotated_url"] = annotated_url

        record_activity(result, source_label="Image")
        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        summary = analyze_video_file(file_path, sample_fps=1)
        SESSION_STATS["total_scans"] += summary.get("frames_analyzed", 0)
        if summary.get("alert_dispatched") and summary.get("timeline"):
            peak = max(summary["timeline"], key=lambda x: x["confidence"])
            SESSION_STATS["incidents_detected"] += 1
            if peak.get("severity") == "high":
                SESSION_STATS["high_severity"] += 1
            SESSION_STATS["erp_tickets"] += 1
            SYNC_LOGS.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "incident_type": peak.get("incident_type", "unknown"),
                "confidence": peak.get("confidence", 0.0),
                "severity": peak.get("severity", "medium"),
                "status": "Telegram Sent + ERPNext Issue Created (Video Peak)"
            })

        return {
            "filename": file.filename,
            "analysis": summary
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/video-feed")
def video_feed(source: str = "0"):
    return StreamingResponse(
        generate_live_frames(source),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/roadsentinel")
async def run_simulation(req: SimulationRequest):
    try:
        result = graph.invoke({
            "mock_class": req.mock_class,
            "mock_confidence": req.mock_confidence
        })
        record_activity(result, source_label="Demo Preset")
        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})
