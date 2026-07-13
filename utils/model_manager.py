"""
Model Management Utility
"""

import logging
from pathlib import Path
from typing import Dict, Any
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models_dir = Path(config['project']['name']) / "models"
        self.models_dir.mkdir(exist_ok=True)
    
    def save_model(self, model: YOLO, filename: str):
        """Save model to models directory"""
        src_path = Path(model.trainer.save_dir) / "weights" / "best.pt"
        dest_path = self.models_dir / filename
        
        if src_path.exists():
            import shutil
            shutil.copy2(src_path, dest_path)
            logger.info(f"Model saved: {dest_path}")
        else:
            logger.error(f"Model not found: {src_path}")