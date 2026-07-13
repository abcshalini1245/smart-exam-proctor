"""
Model Ensemble Utility
"""

import logging
from typing import Dict, Any, List
from ultralytics import YOLO
import numpy as np

logger = logging.getLogger(__name__)


class ModelEnsemble:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def ensemble_predict(self, image_path: str, model_paths: List[str], weights: List[float] = None):
        """Ensemble prediction from multiple models"""
        if weights is None:
            weights = [1.0 / len(model_paths)] * len(model_paths)
        
        all_boxes = []
        all_confs = []
        
        for model_path, weight in zip(model_paths, weights):
            model = YOLO(model_path)
            results = model.predict(image_path, conf=0.25, verbose=False)
            
            for result in results:
                if result.boxes:
                    all_boxes.append(result.boxes.xyxy.cpu().numpy() * weight)
                    all_confs.append(result.boxes.conf.cpu().numpy() * weight)
        
        # Weighted average
        if all_boxes:
            avg_boxes = np.vstack(all_boxes) / sum(weights)
            avg_confs = np.hstack(all_confs) / sum(weights)
            
            # Non-maximum suppression
            # This is a simplified version - use YOLO's built-in NMS for production
            final_boxes = self._nms(avg_boxes, avg_confs)
            
            return final_boxes
        
        return []
    
    def _nms(self, boxes, confs, iou_thresh=0.45):
        """Simple NMS implementation"""
        # Placeholder - use OpenCV or YOLO's NMS
        return boxes, confs