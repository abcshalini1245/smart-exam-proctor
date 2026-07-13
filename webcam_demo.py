"""
Webcam Demo - CPU Compatible
"""

import cv2
from ultralytics import YOLO
from pathlib import Path

def main():
    print("="*60)
    print("WEBCAM FACE DETECTION - CPU")
    print("="*60)
    
    # Find model
    # model_path = Path("runs/train_n/weights/best.pt")
    model_path = Path("models/best.pt")
    if not model_path.exists():
        print("❌ Model not found! Train first with: python train.py")
        return
    
    print(f"✅ Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Open webcam
    print("📹 Opening webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        print("❌ Cannot open webcam!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Lower resolution for CPU
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\nControls: Q = Quit, S = Save screenshot")
    print("⚠️  CPU mode - lower FPS expected")
    print("="*60)
    
    screenshot_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces (CPU optimized)
        results = model.predict(frame, conf=0.25, verbose=False, device='cpu')
        annotated = results[0].plot()
        
        # Add info
        cv2.putText(annotated, "CPU Mode", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        num_faces = len(results[0].boxes) if results[0].boxes else 0
        cv2.putText(annotated, f"Faces: {num_faces}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow('Face Detection - Press Q to quit', annotated)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_count += 1
            filename = f"screenshot_{screenshot_count}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"📸 Saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Demo finished!")

if __name__ == "__main__":
    main()