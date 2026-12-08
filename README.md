# RoadSentinel

RoadSentinel is an AI-assisted road and environmental incident monitoring system built with FastAPI, Jinja2, Tailwind CSS, vanilla JavaScript, YOLOv8, and LangGraph. It provides image analysis, recorded video analysis, live webcam/RTSP monitoring, incident history, system health, and dispatch integration status.

## Technology Stack

- FastAPI and Uvicorn
- Jinja2 server-rendered templates
- Tailwind CSS CDN
- Vanilla JavaScript
- YOLOv8 / Ultralytics
- LangGraph
- OpenCV
- Telegram Bot API
- Google Sheets through gspread
- Optional n8n / ERPNext webhook

## Project Structure

```text
backend/
  app.py          FastAPI routes, API endpoints, session state, incident history
  graph.py        LangGraph workflow
  nodes.py        Detection and dispatch nodes
  state.py        Workflow state type
ai/
  stream_processor.py  Live and recorded video processing
  weights/             Custom YOLO weights location
frontend/
  templates/      Jinja2 pages
  static/app.css  RoadSentinel command-center styling
test/             Sample images
uploaded_images/   Temporary uploaded files
data/              Persistent incident records (generated at runtime)
```

## Installation

```powershell
cd D:\Ghanem\Works\RoadSentinel
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For environments where PowerShell activation is restricted:

```powershell
.\.venv\Scripts\activate.bat
```

## Environment Variables

Create `.env` from `.env.example`:

```env
YOLO_MODEL_PATH=ai/weights/best.pt
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
GOOGLE_SHEET_URL=
N8N_WEBHOOK_URL=
```

The Telegram values are optional. Without both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, Telegram dispatch reports `not_configured`.

Google Sheets requires `GOOGLE_SHEET_URL` and a Google service-account file named `credentials.json` in the repository root.

n8n / ERPNext requires `N8N_WEBHOOK_URL`.

## Model Weights

The default custom weight path is `ai/weights/best.pt`. Set `YOLO_MODEL_PATH` to an alternative valid local weight file if needed. The system requires Ultralytics to load the model before image or video inference can run.

## Run the Application

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open:

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/live`
- `http://127.0.0.1:8000/video`
- `http://127.0.0.1:8000/image`
- `http://127.0.0.1:8000/incidents`
- `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Command overview |
| GET | `/live` | Live monitoring page |
| GET | `/video` | Video analysis page |
| GET | `/image` | Image analysis page |
| GET | `/incidents` | Incident history and geographic placeholder |
| POST | `/analyze-image` | Upload and analyze an image |
| POST | `/analyze-video` | Upload and analyze a video |
| GET | `/video-feed?source=0` | MJPEG webcam or RTSP stream |
| POST | `/roadsentinel` | Run a mock incident through the existing workflow |
| GET | `/api/incidents` | Read stored incident records |
| GET | `/api/analytics` | Read persistent and current-session analytics |
| GET | `/api/health` | Read available configuration and component status |

## Incident Storage

Confirmed detections are stored in `data/incidents.json`, limited to the latest 500 records. Session counters are held in memory and reset when the server restarts. Demo incidents are marked as mock records and are not presented as real-world detections.

The pipeline does not currently produce GPS coordinates, so incident maps use a clear placeholder and do not fabricate locations.

## Telegram Configuration

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. The application sends through the Telegram Bot API only for the workflow branch that dispatches alerts. Frontend status values distinguish success, failure, unknown, and not configured.

## Google Sheets Configuration

Place `credentials.json` in the repository root and set `GOOGLE_SHEET_URL`. Google Sheets logging is optional; missing credentials do not prevent image or video analysis.

## Testing

Check Python syntax:

```powershell
python -m compileall -q backend ai
```

Start the server:

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Test image analysis:

```powershell
curl.exe -F "file=@test/fire.jpg" http://127.0.0.1:8000/analyze-image
```

Test the demo workflow:

```powershell
curl.exe -X POST http://127.0.0.1:8000/roadsentinel -H "Content-Type: application/json" -d "{\"mock_class\":\"fire\",\"mock_confidence\":0.88}"
```

Verify health and stored analytics:

```powershell
curl.exe http://127.0.0.1:8000/api/health
curl.exe http://127.0.0.1:8000/api/analytics
```

## Known Limitations

- GPS coordinates are not available in the current detection pipeline.
- Severity values are rule-based estimates and require human review.
- Live-camera monitoring requires usable webcam or RTSP hardware/source.
- Telegram, Google Sheets, and n8n statuses depend on external credentials and network availability.
- `falling_debris` and other small-object detections may have lower recall.
- The existing Tailwind CDN setup is suitable for demonstration but should be compiled into static CSS for hardened production deployments.
