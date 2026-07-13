"""
Gradio Web Interface
"""

import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np

def create_demo():
    model = YOLO("models/best.pt")
    
    def detect(image, conf):
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        results = model.predict(img_cv, conf=float(conf))
        annotated = results[0].plot()
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    
    interface = gr.Interface(
        fn=detect,
        inputs=[
            gr.Image(type="pil", label="Upload Image"),
            gr.Slider(0.1, 0.9, 0.25, 0.05, label="Confidence")
        ],
        outputs=gr.Image(type="pil", label="Result"),
        title="Face Detection Demo",
        description="Upload an image to detect faces"
    )
    
    return interface

if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=True)