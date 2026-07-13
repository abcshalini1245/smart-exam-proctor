"""
One-Command Demo Launcher
Run this during interview to show everything
"""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

def main():
    print("="*60)
    print("FACE DETECTION - INTERVIEW DEMO LAUNCHER")
    print("="*60)
    
    # Check if model exists
    model_path = Path("runs/train_n/weights/best.pt")
    if not model_path.exists():
        print("Model not found! Training first...")
        subprocess.run([sys.executable, "train.py"])
    
    print("\nChoose demo mode:")
    print("1. Gradio Web Demo (Recommended)")
    print("2. Webcam Live Detection")
    print("3. API Server")
    print("4. All of the above")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice in ['1', '4']:
        print("\n🚀 Launching Gradio Demo...")
        subprocess.Popen([sys.executable, "gradio_demo.py", "--share"])
        time.sleep(5)
        webbrowser.open("http://localhost:7860")
    
    if choice in ['2', '4']:
        print("\n📹 Launching Webcam Demo...")
        subprocess.Popen([sys.executable, "webcam_demo.py"])
    
    if choice in ['3', '4']:
        print("\n🔌 Starting API Server...")
        subprocess.Popen(["uvicorn", "api:app", "--reload", "--host", "0.0.0.0", "--port", "8000"])
        time.sleep(3)
        webbrowser.open("http://localhost:8000/docs")
    
    print("\n" + "="*60)
    print("DEMO RUNNING! Press Ctrl+C to stop")
    print("="*60)
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down demos...")
        sys.exit(0)

if __name__ == "__main__":
    main()