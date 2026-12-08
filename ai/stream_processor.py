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
            results = model.predict(source=frame, conf=0.35, verbose=False)[0]
            frame_dets = []

            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])].lower().replace(" ", "_")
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

def generate_live_frames(source=0):
    """توليد بث حي MJPEG للمتصفح مع رسم المربعات وإرسال تنبيهات محكومة بـ Cooldown"""
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    temp_live = "uploaded_images/temp_live_frame.jpg"

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.5)
                continue

            results = model.predict(source=frame, conf=0.35, verbose=False)[0]
            annotated_frame = frame.copy()

            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])].lower().replace(" ", "_")
                if cls_name not in ALLOWED_CLASSES:
                    continue

                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(annotated_frame, f"{cls_name} {conf:.2f}", (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                if conf >= 0.5 and can_dispatch_alert(cls_name):
                    cv2.imwrite(temp_live, frame)
                    graph.invoke({"image_path": temp_live})

            _, buffer = cv2.imencode('.jpg', annotated_frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        cap.release()
        if os.path.exists(temp_live):
            os.remove(temp_live)
