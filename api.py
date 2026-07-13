"""
FastAPI Service
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO
import shutil
import cv2
import numpy as np
from pathlib import Path

app = FastAPI(title="Face Detection API")
model = YOLO("runs/train_s/weights/best.pt")

@app.get("/")
def root():
    return {"message": "Face Detection API is running"}

@app.post("/detect")
async def detect_faces(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    temp_path = Path("temp_image.jpg")
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    results = model.predict(str(temp_path), conf=0.25)
    
    detections = []
    for result in results:
        for box in result.boxes:
            detections.append({
                "x1": float(box.xyxy[0][0]),
                "y1": float(box.xyxy[0][1]),
                "x2": float(box.xyxy[0][2]),
                "y2": float(box.xyxy[0][3]),
                "confidence": float(box.conf[0])
            })
    
    temp_path.unlink()
    return {"detections": detections, "count": len(detections)}