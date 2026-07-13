"""
Comprehensive Evaluation Suite
Per-class metrics, error analysis, and performance profiling
"""

import yaml
import json
import logging
from pathlib import Path
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.metrics import AdvancedMetrics
from utils.visualizer import PublicationVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnterpriseEvaluator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.project_path = Path(self.config['project']['name'])
        self.metrics_calc = AdvancedMetrics(self.config)
        self.visualizer = PublicationVisualizer(self.config)
    
    def evaluate_all_models(self):
        """Evaluate all trained models"""
        logger.info("Starting comprehensive evaluation...")
        
        # Find all models
        # model_paths = list(self.project_path.rglob("*_final.pt"))
        # model_paths = list(self.project_path.rglob("best.pt"))
        model_paths = list(Path("models").rglob("best.pt"))
        
        # if not model_paths:
        #     logger.error("No models found!")
        #     return
        if not model_paths:
         logger.error("No models found!")
         return None, None
        
        evaluation_results = {}
        
        for model_path in model_paths:
            model_name = model_path.stem.replace("_final", "")
            logger.info(f"Evaluating {model_name}...")
            
            # Load model
            model = YOLO(str(model_path))
            
            # Run validation at multiple confidence thresholds
            model_results = {}
            for conf in self.config['evaluation']['confidence_thresholds']:
                logger.info(f"  Testing conf={conf}")
                
                metrics = model.val(
                    data=str(Path(self.config['dataset']['path']) / self.config['dataset']['data_yaml']),
                    split='val',
                    conf=conf,
                    iou=self.config['evaluation']['iou_threshold'],
                    save_json=True,
                    project=str(self.project_path / "evaluations"),
                    name=f"{model_name}_conf{conf}"
                )
                
                model_results[f"conf_{conf}"] = {
                    'mAP50': metrics.results_dict.get('metrics/mAP50(B)', 0),
                    'precision': metrics.results_dict.get('metrics/precision(B)', 0),
                    'recall': metrics.results_dict.get('metrics/recall(B)', 0),
                    'f1': metrics.results_dict.get('metrics/f1(B)', 0)
                }
            
            # Advanced metrics
            advanced_metrics = self.metrics_calc.calculate_advanced_metrics(model, model_path)
            model_results['advanced'] = advanced_metrics
            
            evaluation_results[model_name] = model_results
        
        # Save results
        results_path = self.project_path / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        
        # Create comparison plots
        self.visualizer.plot_model_comparison(evaluation_results)
        
        # Find best model
        best_model = self._find_best_model(evaluation_results)
        logger.info(f"Best model: {best_model}")
        
        return evaluation_results, best_model
    
    def _find_best_model(self, results):
        """Find best model based on mAP50 at conf=0.25"""
        best_score = 0
        best_model = None
        
        for model_name, model_results in results.items():
            score = model_results['conf_0.25']['mAP50']
            if score > best_score:
                best_score = score
                best_model = model_name
        
        return best_model, best_score


if __name__ == "__main__":
    evaluator = EnterpriseEvaluator()
    # results, best_model = evaluator.evaluate_all_models()
    
    # print("\n" + "="*60)
    # print("EVALUATION COMPLETE - BEST MODEL")
    # print("="*60)
    # print(f"Best Model: {best_model[0]}")
    # print(f"mAP50: {best_model[1]:.4f}")

    results, best_model = evaluator.evaluate_all_models()

if best_model is not None:
    print(f"Best Model: {best_model[0]}")
    print(f"mAP50: {best_model[1]:.4f}")
else:
    print("No models evaluated.")