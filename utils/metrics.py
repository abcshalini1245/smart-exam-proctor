"""
Advanced Metrics Calculation
"""
from pathlib import Path
import logging
from typing import Dict, Any
from ultralytics import YOLO
import numpy as np

logger = logging.getLogger(__name__)


class AdvancedMetrics:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def calculate_advanced_metrics(self, model: YOLO, model_path: str) -> Dict[str, Any]:
        """Calculate advanced metrics"""
        
        # Run validation
        metrics = model.val(
            data=str(Path(self.config['dataset']['path']) / self.config['dataset']['data_yaml']),
            split='val',
            conf=0.25,
            iou=0.45
        )
        
        # Calculate additional metrics
        results_dict = metrics.results_dict
        
        advanced = {
            'fps': self._calculate_fps(model),
            'model_size_mb': self._get_model_size(model_path),
            'params_m': results_dict.get('model/parameters', 0) / 1e6,
            'flops_g': results_dict.get('model/FLOPs', 0) / 1e9
        }
        
        return advanced
    
    def _calculate_fps(self, model: YOLO) -> float:
        """Calculate inference FPS"""
        import time
        
        # Use a dummy image
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        start = time.time()
        for _ in range(100):
            model.predict(dummy_img, verbose=False)
        elapsed = time.time() - start
        
        return 100 / elapsed
    
    def _get_model_size(self, model_path: str) -> float:
        """Get model file size in MB"""
        import os
        return os.path.getsize(model_path) / (1024 * 1024)