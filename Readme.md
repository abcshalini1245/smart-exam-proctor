# 🎓 Enterprise AI Exam Proctoring System using YOLOv8


An AI-powered exam proctoring system that detects suspicious activities during online examinations using **YOLOv8**, **OpenCV**, and **FastAPI**. The system performs real-time monitoring on the student's machine to identify potential cheating behaviors while maintaining low latency and privacy.

---

## 🚀 Features

- ✅ Face Presence Detection
- ✅ Multiple Person Detection
- ✅ Mobile Phone Detection
- ✅ Head Turned Away Detection
- ✅ Real-time Video Monitoring
- ✅ Audio & Visual Alerts
- ✅ Violation Logging
- ✅ Automatic Report Generation
- ✅ FastAPI REST API
- ✅ Gradio Demo Interface
- ✅ Webcam Demo
- ✅ CPU Optimized (No GPU Required)

---

## 🛠 Tech Stack

- Python
- Ultralytics YOLOv8
- PyTorch
- OpenCV
- FastAPI
- Gradio
- NumPy
- PyYAML
- ONNX
- Pytest

---

# Project Architecture

```
face_detection_enterprise/

├── models/
│   └── best.pt
│
├── utils/
├── tests/
│
├── api.py
├── cheating_detection.py
├── exam_proctor.py
├── webcam_demo.py
├── gradio_demo.py
├── demo.py
├── evaluate.py
├── train.py
├── config.yaml
├── requirements.txt
└── main.py
```

---

# Detection Pipeline

```
Webcam
    │
    ▼
Capture Frame
    │
    ▼
YOLOv8 Face Detection
    │
    ├────────► Face Missing
    │
    ├────────► Multiple People
    │
    ├────────► Phone Detection
    │
    └────────► Head Position Analysis
                    │
                    ▼
          Generate Alerts
                    │
                    ▼
          Save Report & Video
```

---

# Cheating Behaviors Detected

| Behavior | Detection Method |
|-----------|------------------|
| Face Missing | No face detected for more than 3 seconds |
| Multiple People | More than one face detected |
| Phone Usage | YOLOv8 COCO Cell Phone Detection |
| Looking Away | Face center moves away from screen center |

---

# Model Details

### Face Detection Model

- Custom trained YOLOv8 model
- Final model: `models/best.pt`

### Phone Detection Model

- Pre-trained YOLOv8 Nano
- COCO Dataset
- Cell Phone Class (67)

---

# Training Configuration

- Transfer Learning
- AdamW Optimizer
- Learning Rate: 0.01
- Weight Decay: 0.0005
- Cosine Learning Rate Scheduler
- 30 Epochs
- Early Stopping
- Data Augmentation

### Augmentations

- Mosaic
- MixUp
- Rotation
- Horizontal Flip
- HSV Color Jitter

---

# Performance

| Metric | Value |
|--------|--------|
| Precision | 95.8% |
| Recall | 72.5% |
| mAP@50 | 89.13% |
| mAP@50-95 | 64.3% |
| CPU Inference | ~9 FPS |

---

# Installation

```bash
git clone https://github.com/<username>/face_detection_enterprise.git

cd face_detection_enterprise

pip install -r requirements.txt
```

---

# Run

### Webcam Demo

```bash
python webcam_demo.py
```

### Complete Exam Proctor

```bash
python exam_proctor.py
```

### Gradio Demo

```bash
python gradio_demo.py
```

### FastAPI

```bash
uvicorn api:app --reload
```

---

# API

Upload an image to the REST API.

Returns

- Bounding Boxes
- Detection Confidence
- Face Count

---

# Why YOLOv8?

- Lightweight
- Real-time inference
- Excellent speed/accuracy trade-off
- Runs efficiently on CPU
- Suitable for deployment on student laptops

---

# Engineering Decisions

- Uses a **dual-model approach**:
  - Custom-trained YOLOv8 face detector (`best.pt`)
  - Pre-trained YOLOv8 Nano for mobile phone detection
- Removed MediaPipe gaze tracking to improve CPU performance.
- Uses persistence-based violation detection (3-second threshold) to reduce false positives.
- Modular architecture with configurable parameters via `config.yaml`.

---

# Future Improvements

- Voice Activity Detection
- Face Recognition
- Browser Lockdown
- Screen Recording
- Cloud Synchronization
- PostgreSQL Integration
- AWS S3 Storage
- Docker Deployment

---

# Author

**Shalini Upadhyay**

M.Tech Computer Science  
National Institute of Technology Durgapur

LinkedIn:
https://www.linkedin.com/in/shalini-upadhyay-091b82241/

---