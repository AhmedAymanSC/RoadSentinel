# 🛡️ RoadSentinel: Intelligent Road & Environment Incident Detection

An automated Computer Vision and Agentic decision-support system built with **YOLOv8**, **FastAPI**, and **LangGraph** to detect non-vehicular road and environmental hazards in real time, assess visual impact severity, and dispatch structured emergency alerts.

---

## 🎯 Key Capabilities

* **Multi-Hazard Visual Detection:** Custom-trained **YOLOv8n** model detecting four critical non-vehicular incident classes:
* `flood` (Waterlogging & road flooding)
* `fire` (Active fires & heavy smoke)
* `road_collapse` (Structural road & infrastructure collapse)
* `falling_debris` (Surface debris & structural fragments)


* **Agentic Decision Pipeline (LangGraph):** Stateful workflow orchestrating detection filtering, affected bounding-box area ratio calculation, deterministic rule-based severity classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and automated dispatch.
* **Automated Alerting & Audit Logging:**
* Instant visual and text alerts dispatched via **Telegram Bot API**.
* Structured incident logging to **Google Sheets** for operational tracking.


* **RESTful API Interface:** High-performance **FastAPI** backend with interactive Swagger UI documentation (`/docs`).

---

## 🏗️ System Architecture

```text
[Image Input / Camera Feed]
           │
           ▼
   ┌───────────────┐
   │  FastAPI App  │  (POST /analyze-image)
   └───────┬───────┘
           │
           ▼
┌─────────────────────────────────────────────────────────┐
│                  LangGraph Workflow                     │
│                                                         │
│  1. Detect Node   ──► Custom YOLOv8n (weights/best.pt)   │
│         │                                               │
│  2. Assess Node   ──► Area Ratio & Rule-Based Severity  │
│         │                                               │
│  3. Dispatch Node ──► Telegram Alert + Google Sheets    │
└─────────────────────────────────────────────────────────┘

```

---

## 📊 Model Performance (Validation Metrics)

Trained for **15 epochs** (`imgsz=640`) on a merged and deduplicated multi-source dataset (**8,484** training images, **740** validation images):

| Incident Class | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- |
| **`flood`** | 79.5% | 83.3% | **85.4%** | 71.2% |
| **`fire`** | 69.3% | 74.8% | **76.6%** | 43.6% |
| **`road_collapse`** | 77.7% | 66.6% | **73.6%** | 48.6% |
| **`falling_debris`** | 33.3% | 14.9% | **16.2%** | 7.4% |
| **Overall (`all`)** | **64.9%** | **59.9%** | **63.0%** | **42.7%** |

> *Full training curves, confusion matrices, and validation predictions are available in [`roadsentinel_results/`](https://www.google.com/search?q=./roadsentinel_results).*

---

## 📁 Project Structure

```text
roadsentinel2/
├── app.py                  # FastAPI server & API endpoints
├── graph.py                # LangGraph state machine definition
├── nodes.py                # Detection, severity assessment, and alerting nodes
├── state.py                # TypedDict state schema
├── weights/
│   └── best.pt             # Trained YOLOv8n weights
├── roadsentinel_results/   # Training metrics, curves, and confusion matrices
├── test/                   # Sample test images
├── requirements.txt        # Python dependencies
└── .gitignore              # Git exclusion rules

```

---

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/AhmedAymanSC/RoadSentinel.git
cd RoadSentinel

```

### 2. Create & Activate Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate        # On Linux/macOS
# .venv\Scripts\activate         # On Windows

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

### 4. Configure Environment Variables

Create a `.env` file in the root directory:

```env
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
TELEGRAM_CHAT_ID=your_telegram_chat_id
GOOGLE_SHEET_URL=your_google_sheet_url

```

*(Optional: Place your Google Service Account `credentials.json` in the root directory to enable Google Sheets logging).*

### 5. Run the Server

```bash
uvicorn app:app --reload

```

Open **`[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`** in your browser and test the **`POST /analyze-image`** endpoint.

---

## ⚠️ Known Limitations & Future Work

* **Small Object Recall (`falling_debris`):** Fine-grained debris exhibits lower recall due to small bounding-box scale and class imbalance; future iterations will incorporate SAHI (Slicing Aided Hyper Inference) and targeted oversampling.
* **2D Visual Estimation:** Severity scoring relies on 2D bounding-box area ratios rather than physical depth or structural LiDAR measurements.
* **Temporal Deduplication:** Adding frame-to-frame object tracking (ByteTrack) for continuous RTSP video streams to prevent duplicate alerts.
