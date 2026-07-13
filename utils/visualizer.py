"""
Publication-Quality Visualizations
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
import cv2
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)


class PublicationVisualizer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.viz_dir = Path(config['project']['name']) / "visualizations"
        self.viz_dir.mkdir(exist_ok=True)
        
        plt.style.use('seaborn-v0_8-whitegrid')
        # sns.set_palette("tableau-colorblind10")
        sns.set_palette("tab10")
        plt.rcParams['font.size'] = 12
    
    def plot_model_comparison(self, results: Dict[str, Any]):
        """Create model comparison plot"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        models = list(results.keys())
        confs = [f"conf_{c}" for c in self.config['evaluation']['confidence_thresholds']]
        
        # mAP50 vs Confidence
        ax = axes[0, 0]
        for model in models:
            ax.plot([float(c.split('_')[1]) for c in confs], 
                   [results[model][c]['mAP50'] for c in confs], 
                   marker='o', linewidth=2, label=model)
        ax.set_xlabel('Confidence Threshold')
        ax.set_ylabel('mAP@50')
        ax.set_title('mAP@50 vs Confidence')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Model comparison plot saved")