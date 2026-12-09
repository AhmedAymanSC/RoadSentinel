import os
import random
from datetime import datetime

import requests
from dotenv import load_dotenv
from PIL import Image
from ultralytics import YOLO

from backend.state import AlertState

load_dotenv()

# الفئات الخمس الرسمية المذكورة في خطة المشروع فقط
ALLOWED_CLASSES = {
    "flood",
    "fire",
    "road_collapse",
    "falling_debris",
    "industrial_incident",
}

RECS = {
    "flood": "Inspect affected road sections and assess safe access.",
    "fire": "Alert the relevant emergency response service and avoid the affected area.",
    "road_collapse": "Restrict access to the affected section pending inspection.",
    "falling_debris": "Assess the obstruction and arrange safe clearance.",
    "industrial_incident": "Alert emergency services immediately and evacuate the surrounding area.",
}

# تحميل موديل المشروع المدرب (weights/best.pt) أو الافتراضي لحين انتهاء التدريب
MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "ai/weights/best.pt")
model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else YOLO("yolov8n.pt")


# ---------- Node 1: Detection + Impact Area ----------
def detect(state: AlertState) -> AlertState:
    img_path = state.get("image_path")

    if img_path and os.path.exists(img_path):
        with Image.open(img_path) as img:
            img_w, img_h = img.size
            total_area = img_w * img_h

        results = model.predict(source=img_path, conf=0.35, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls_name = model.names[int(box.cls[0])].lower().replace(" ", "_")
            # تجاهل تام لأي فئة خارج نطاق كوارث المشروع الخمس
            if cls_name not in ALLOWED_CLASSES:
                continue

            conf = round(float(box.conf[0]), 2)
            x1, y1, x2, y2 = [round(x, 1) for x in box.xyxy[0].tolist()]
            box_area = (x2 - x1) * (y2 - y1)
            area_ratio = round(box_area / total_area, 4) if total_area > 0 else None

            detections.append({
                "class": cls_name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "area_ratio": area_ratio,
            })

        if not detections:
            return {
                "incident_detected": False,
                "incident_type": None,
                "confidence": 0.0,
                "detections": [],
                "impact": {"affected_area_ratio": None},
                "mock": False,
            }

        best = max(detections, key=lambda x: x["confidence"])
        return {
            "incident_detected": True,
            "incident_type": best["class"],
            "confidence": best["confidence"],
            "detections": [{
                "class": d["class"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],
                "area_ratio": d["area_ratio"],
            } for d in detections],
            "impact": {"affected_area_ratio": best["area_ratio"]},
            "mock": False,
        }

    # وضع المحاكاة للاختبار بدون صورة
    cls = state.get("mock_class") or random.choice(list(ALLOWED_CLASSES))
    if cls not in ALLOWED_CLASSES:
        cls = "fire"
    conf = state.get("mock_confidence")
    if conf is None:
        conf = round(random.uniform(0.3, 0.95), 2)
    detected = conf >= 0.35
    return {
        "incident_detected": detected,
        "incident_type": cls if detected else None,
        "confidence": conf,
        "detections": [{"class": cls, "confidence": conf, "bbox": [120, 80, 420, 350]}] if detected else [],
        "impact": {"affected_area_ratio": 0.145 if detected else None},
        "mock": True,
    }


# ---------- Router ----------
def route(state: AlertState) -> str:
    if state["incident_detected"] and state["confidence"] >= 0.28:
        return "alert_path"
    return "review_path"


# ---------- Node 2: Incident Confirmed ----------
def alert_path(state: AlertState) -> AlertState:
    c = state["confidence"]
    area_ratio = state.get("impact", {}).get("affected_area_ratio") or 0.0

    # تقييم الخطورة بناءً على نوع الحادثة والثقة ونسبة المساحة المتضررة
    inc_type = (state.get("incident_type") or "").lower()
    critical_types = {"fire", "road_collapse", "accident"}
    if c >= 0.75 or area_ratio >= 0.22 or (inc_type in critical_types and (c >= 0.60 or area_ratio >= 0.12)):
        severity = "HIGH"
    else:
        severity = "MEDIUM"

    action = RECS.get(state["incident_type"], "Request human assessment of the affected road section.")
    message = (
        "🚨 RoadSentinel Alert\n"
        f"Incident: {state['incident_type']}\n"
        f"Location: {state.get('location') or 'Unspecified Sector'}\n"
        f"Confidence: {c * 100:.0f}%\n"
        f"Estimated Impact Area: {area_ratio * 100:.1f}% of frame\n"
        f"Estimated Severity: {severity} (rule-based, not verified)\n"
        f"Recommendation: {action}\n"
        "⚠️ Decision-support only: Requires human review."
        + ("\n(Mock detection - demo)" if state.get("mock") else "")
    )
    return {
        "severity": severity.lower(),
        "recommendation": {
            "action": action,
            "requires_human_review": True,
        },
        "requires_human_review": True,
        "message": message,
    }


# ---------- Node 3: Low Confidence / Unsupported ----------
def review_path(state: AlertState) -> AlertState:
    message = (
        f"ℹ️ RoadSentinel: no supported incident reliably detected "
        f"(confidence {state['confidence'] * 100:.0f}%).\n"
        "Unsupported input or low-confidence detection - human review recommended."
    )
    return {
        "severity": "unavailable",
        "recommendation": {
            "action": "Human review recommended.",
            "requires_human_review": True,
        },
        "requires_human_review": True,
        "message": message,
    }


# ---------- Node 4: Telegram ----------
def send_telegram(state: AlertState) -> AlertState:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram not configured - skipping.")
        return {"telegram_status": "not_configured"}
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        res = requests.post(url, json={"chat_id": chat_id, "text": state["message"]}, timeout=10)
        if res.ok:
            return {"telegram_status": "success"}
        return {"telegram_status": "failed"}
    except requests.RequestException:
        return {"telegram_status": "failed"}


# ---------- Node 5: Google Sheets ----------
def log_sheet(state: AlertState) -> AlertState:
    sheet_url = os.getenv("GOOGLE_SHEET_URL")
    if not sheet_url or not os.path.exists("credentials.json"):
        print("Google Sheets not configured - skipping.")
        return {"sheets_status": "not_configured"}
    try:
        import gspread
        gc = gspread.service_account(filename="credentials.json")
        sheet = gc.open_by_url(sheet_url).sheet1
        rec_text = state["recommendation"]["action"] if isinstance(state["recommendation"], dict) else str(state["recommendation"])
        sheet.append_row([
            datetime.now().isoformat(),
            state.get("incident_type") or "none",
            state["confidence"],
            state["severity"],
            rec_text,
            str(state["requires_human_review"]),
            state.get("location") or "Unspecified Sector",
        ])
        return {"sheets_status": "success"}
    except Exception:
        return {"sheets_status": "failed"}

# ---------- Node 6: n8n + ERPNext Workflow ----------
def send_to_n8n(state: AlertState) -> AlertState:
    webhook_url = os.getenv("N8N_WEBHOOK_URL")
    if not webhook_url:
        print("N8N_WEBHOOK_URL not configured - skipping.")
        return {"n8n_status": "not_configured"}
    payload = {
        "incident_detected": state.get("incident_detected", False),
        "incident_type": state.get("incident_type"),
        "confidence": state.get("confidence", 0.0),
        "detections": state.get("detections", []),
        "impact": state.get("impact", {}),
        "severity": state.get("severity"),
        "location": state.get("location") or "Unspecified Sector",
        "mock": False
    }
    try:
        res = requests.post(webhook_url, json=payload, timeout=15)
        print(f"n8n Workflow triggered: {res.status_code} | {res.text[:120]}")
        return {"n8n_status": "success" if res.ok else "failed"}
    except Exception as e:
        print(f"n8n Webhook error (non-blocking): {e}")
        return {"n8n_status": "failed"}
