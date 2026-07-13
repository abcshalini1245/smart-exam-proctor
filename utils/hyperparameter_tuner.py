"""
Hyperparameter Tuning with Optuna
"""

import optuna
import logging
from ultralytics import YOLO
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def objective(self, trial):
        """Optuna objective function"""
        params = {
            'lr0': trial.suggest_float('lr0', 1e-5, 1e-1, log=True),
            'lrf': trial.suggest_float('lrf', 0.01, 1.0),
            'momentum': trial.suggest_float('momentum', 0.6, 0.98),
            'weight_decay': trial.suggest_float('weight_decay', 0.0, 0.001, log=True),
            'warmup_epochs': trial.suggest_int('warmup_epochs', 0, 5),
            'box': trial.suggest_float('box', 0.02, 0.2),
            'cls': trial.suggest_float('cls', 0.2, 4.0),
            'dfl': trial.suggest_float('dfl', 0.4, 6.0)
        }
        
        model = YOLO('yolov8n.pt')
        
        results = model.train(
            data=str(Path(self.config['dataset']['path']) / self.config['dataset']['data_yaml']),
            epochs=30,
            batch=16,
            **params,
            project=str(Path(self.config['project']['name']) / "runs"),
            name=f"trial_{trial.number}",
            val=False
        )
        
        return results.results_dict.get('metrics/mAP50(B)', 0)
    
    def run_optimization(self, n_trials=50):
        """Run hyperparameter optimization"""
        logger.info(f"Starting hyperparameter optimization: {n_trials} trials")
        
        study = optuna.create_study(direction='maximize')
        study.optimize(self.objective, n_trials=n_trials)
        
        logger.info(f"Best params: {study.best_params}")
        logger.info(f"Best value: {study.best_value:.4f}")
        
        return study.best_params