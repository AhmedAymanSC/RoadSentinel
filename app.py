import os
import shutil
from typing import Optional
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from graph import graph

app = FastAPI(title="RoadSentinel API")

UPLOAD_DIR = "uploaded_images"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class SimulationRequest(BaseModel):
    mock_class: Optional[str] = None
    mock_confidence: Optional[float] = None


# 1. Endpoint رفع الصورة وتحليلها مباشرة بـ YOLO
@app.post("/analyze-image")
async def analyze_image(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = graph.invoke({"image_path": file_path})
    return result


# 2. Endpoint المحاكاة القديم (يبقى متاحاً للتجربة بدون صورة)
@app.post("/roadsentinel")
async def run_simulation(req: SimulationRequest):
    result = graph.invoke({
        "mock_class": req.mock_class,
        "mock_confidence": req.mock_confidence
    })
    return result