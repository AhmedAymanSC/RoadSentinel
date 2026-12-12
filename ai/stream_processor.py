LIVE_VISUAL_ALARM = {"seq": 0, "label": ""}
import uuid
from datetime import datetime
from backend.database import insert_incident, increment_scans
import threading
import os
import time
import cv2
from backend.graph import graph
from backend.nodes import model, ALLOWED_CLASSES

# منع تكرار التنبيهات في البث المباشر (60 ثانية لكل نوع كارثة)
LAST_ALERT_TIME = {}
COOLDOWN_SECONDS = 60

def can_dispatch_alert(incident_type: str) -> bool:
    now = time.time()
    if now - LAST_ALERT_TIME.get(incident_type, 0) >= COOLDOWN_SECONDS:
        LAST_ALERT_TIME[incident_type] = now
        return True
    return False

def analyze_video_file(video_path: str, sample_fps: int = 1):
    """فحص فيديو مسجل وإرسال تنبيه واحد فقط لأخطر لحظة (Peak Incident)"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, int(fps / sample_fps))

    frame_idx = 0
    analyzed_count = 0
    incidents_timeline = []
    
    best_frame = None
    best_conf = 0.0
    temp_best_path = "uploaded_images/best_vid_frame.jpg"

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            analyzed_count += 1
            h, w, _ = frame.shape
            total_area = w * h

            # فحص سريع بـ YOLO بدون إرسال رسائل لكل فريم
            results = model.predict(source=frame, conf=0.60, verbose=False)[0]
            frame_dets = []

            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])].lower().replace(" ", "_").replace("-", "_").replace("-", "_")
                if cls_name not in ALLOWED_CLASSES:
                    continue
                conf = round(float(box.conf[0]), 2)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area_ratio = round(((x2 - x1) * (y2 - y1)) / total_area, 4)
                frame_dets.append((cls_name, conf, area_ratio))

            if frame_dets:
                top_cls, top_conf, top_area = max(frame_dets, key=lambda x: x[1])
                severity = "high" if (top_conf >= 0.8 or top_area >= 0.25) else ("medium" if top_conf >= 0.5 else "unavailable")
                
                incidents_timeline.append({
                    "timestamp_sec": round(frame_idx / fps, 2),
                    "incident_type": top_cls,
                    "confidence": top_conf,
                    "severity": severity,
                    "impact_ratio": top_area
                })

                # حفظ أخطر فريم في الفيديو لإرسال تنبيه واحد عنه فقط
                if top_conf > best_conf:
                    best_conf = top_conf
                    best_frame = frame.copy()

        frame_idx += 1

    cap.release()

    # إرسال تنبيه واحد مجمّع على تليجرام وجوجل شيتس فقط إذا تأكدت حادثة (>= 0.5)
    alert_dispatched = False
    if best_frame is not None and best_conf >= 0.5:
        cv2.imwrite(temp_best_path, best_frame)
        graph.invoke({"image_path": temp_best_path})
        alert_dispatched = True
        if os.path.exists(temp_best_path):
            os.remove(temp_best_path)

    return {
        "frames_analyzed": analyzed_count,
        "total_incidents": len(incidents_timeline),
        "alert_dispatched": alert_dispatched,
        "timeline": incidents_timeline
    }

ACTIVE_STREAM_ID = 0
CAMERA_LOCK = threading.Lock()
_cascade_cls = getattr(cv2, "CascadeClassifier", None)
FACE_CASCADE = _cascade_cls(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if (_cascade_cls and hasattr(cv2, "data")) else None

def _dispatch_async(image_path: str, location: str):
    try:
        res = graph.invoke({"image_path": image_path, "location": location})
        if res.get("incident_detected"):
            insert_incident({
                "id": uuid.uuid4().hex,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": "Live Stream",
                "location": location,
                "filename": "live_camera",
                "incident_type": res.get("incident_type"),
                "confidence": res.get("confidence"),
                "severity": res.get("severity", "medium"),
                "detections": res.get("detections", []),
                "affected_area_ratio": res.get("impact", {}).get("affected_area_ratio"),
                "duration_ms": 0,
                "mock": False,
                "telegram_status": res.get("telegram_status", "unknown"),
                "sheets_status": res.get("sheets_status", "unknown"),
                "n8n_status": res.get("n8n_status", "unknown"),
            })
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

def stop_live_stream():
    global ACTIVE_STREAM_ID
    ACTIVE_STREAM_ID += 1
    return {"status": "stopped"}

def _open_camera_cross_platform(source):
    # لو الرابط RTSP أو ملف فيديو افتحه مباشرة
    if not isinstance(source, int):
        return cv2.VideoCapture(source)

    # تحديد الباك إند المناسب: DirectShow لويندوز، والافتراضي (V4L2) للينكس
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY

    # ترتيب المحاولة: المصدر المطلوب أولاً، ثم البديل (0 أو 1) تلقائياً
    candidates = [source, 0 if source != 0 else 1]
    for cam_idx in candidates:
        cap = cv2.VideoCapture(cam_idx, backend)
        if cap is not None and cap.isOpened():
            if os.name != "nt":
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, _ = cap.read()
            if ret:
                return cap
            cap.release()
    return None

def generate_live_frames(source=0, location: str = "Unspecified Sector"):
    global ACTIVE_STREAM_ID
    ACTIVE_STREAM_ID += 1
    my_id = ACTIVE_STREAM_ID

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if not CAMERA_LOCK.acquire(timeout=5.0):
        return

    cap = None
    detection_streak = {}
    frame_counter = 0

    try:
        if my_id != ACTIVE_STREAM_ID:
            return

        cap = _open_camera_cross_platform(source)
        if cap is None:
            return

        while cap.isOpened() and my_id == ACTIVE_STREAM_ID:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_counter += 1
            if frame_counter % 30 == 0:
                increment_scans(1)

            h, w, _ = frame.shape
            total_area = w * h
            faces = ()
            if FACE_CASCADE is not None and not FACE_CASCADE.empty():
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(50, 50))

            results = model.predict(source=frame, conf=0.15, verbose=False)[0]
            annotated_frame = frame.copy()
            seen_in_frame = set()

            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])].lower().replace(" ", "_").replace("-", "_").replace("-", "_")
                if cls_name not in ALLOWED_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                area_ratio = ((x2 - x1) * (y2 - y1)) / total_area

                # قواعد مخصصة: الحريق يحتاج ثقة أعلى ومساحة أصغر، بينما الفيضان يغطي مساحة واسعة وثقته أقل
                if cls_name == "fire":
                    if conf < 0.35 or area_ratio > 0.45:
                        continue
                else:
                    if conf < 0.36 or area_ratio < 0.22 or area_ratio > 0.85:
                        continue

                # تجاهل المربع إذا كان يحتوي على وجه بشري (منع الإنذارات الكاذبة على الأشخاص)
                is_human = False
                for (fx, fy, fw, fh) in faces:
                    fcx, fcy = fx + fw // 2, fy + fh // 2
                    if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                        is_human = True
                        break
                if is_human:
                    continue

                # فلتر لوني: الحريق الحقيقي يحتاج تشبعاً لونياً دافئاً (يستبعد الهودي الرمادي وإضاءة الغرفة الباهتة)
                if cls_name == "fire":
                    roi = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                    if roi.size > 0:
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        mean_sat = float(hsv_roi[:, :, 1].mean())
                        max_val = float(hsv_roi[:, :, 2].max())
                        bright_ratio = float((hsv_roi[:, :, 2] > 210).mean())
                        # النار الحقيقية فيها بيكسلات شديدة السطوع (قلب اللهب الأبيض) أو تشبع لوني دافئ
                        if mean_sat < 60.0 and bright_ratio < 0.03:
                            continue

                seen_in_frame.add(cls_name)
                detection_streak[cls_name] = detection_streak.get(cls_name, 0) + 1

                conf = float(box.conf[0])
                color = (0, 0, 255) if detection_streak[cls_name] >= 2 else (0, 165, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(annotated_frame, f"{cls_name.upper()} {conf*100:.0f}%", (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                if detection_streak[cls_name] >= 2:
                    if detection_streak[cls_name] == 2:
                        LIVE_VISUAL_ALARM["seq"] += 1
                        LIVE_VISUAL_ALARM["label"] = f"{cls_name.upper()} DETECTED ({conf*100:.0f}%)"
                    print(f"🔥 Live Det: {cls_name} ({conf:.2f})")
                    min_alert_conf = 0.38 if cls_name == "fire" else 0.22
                    if conf >= min_alert_conf and can_dispatch_alert(cls_name):
                        alert_img = f"uploaded_images/live_{int(time.time())}.jpg"
                        cv2.imwrite(alert_img, frame)
                        threading.Thread(target=_dispatch_async, args=(alert_img, location), daemon=True).start()

            for cls_name in list(detection_streak.keys()):
                if cls_name not in seen_in_frame:
                    detection_streak[cls_name] = 0

            _, buffer = cv2.imencode(".jpg", annotated_frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        if cap is not None:
            cap.release()
        CAMERA_LOCK.release()
