"""
Enterprise Multi-Model Training Pipeline - CPU Compatible
Trains multiple YOLOv8 models with cross-validation and hyperparameter tuning
"""

import yaml
import torch
import optuna
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime
import json
import logging
from utils.model_manager import ModelManager
from utils.hyperparameter_tuner import HyperparameterTuner


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnterpriseTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.project_path = Path(self.config['project']['name'])
        self.project_path.mkdir(exist_ok=True)
        
        # Check device
        self.device = 'cpu'
        self.half = False
        if torch.cuda.is_available():
            self.device = self.config['project']['device']
            self.half = True
            logger.info(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("⚠️  Using CPU - Training will be slower")
        
        self.model_manager = ModelManager(self.config)
        self.tuner = HyperparameterTuner(self.config)
        
        # Set seed for reproducibility
        torch.manual_seed(self.config['project']['seed'])
    
    def run_cross_validation(self, model_size: str):
        """Run k-fold cross-validation"""
        from sklearn.model_selection import KFold
        
        logger.info(f"Starting {self.config['cross_validation']['folds']}-fold CV for YOLOv8{model_size}")
        
        # Get all image paths
        train_dir = Path(self.config['dataset']['path']) / "train" / "images"
        all_images = list(train_dir.rglob('*.jpg'))
        
        kfold = KFold(n_splits=self.config['cross_validation']['folds'], shuffle=True, random_state=42)
        cv_results = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(all_images)):
            logger.info(f"Training Fold {fold+1}/{self.config['cross_validation']['folds']}")
            
            # Create fold-specific data.yaml
            fold_config = self._create_fold_config(all_images, train_idx, val_idx, fold)
            
            # Train model
            model, metrics = self._train_single_model(model_size, fold_config, f"fold_{fold}")
            cv_results.append(metrics)
            
            # Save fold model
            self.model_manager.save_model(model, f"yolov8{model_size}_fold_{fold}.pt")
        
        # Average CV results
        avg_metrics = self._average_cv_results(cv_results)
        logger.info(f"CV Results for YOLOv8{model_size}: {avg_metrics}")
        
        return avg_metrics  # FIXED: was avg_results
    
    def _create_fold_config(self, all_images, train_idx, val_idx, fold_num):
        """Create data.yaml for a fold"""
        # Implementation depends on your dataset structure
        fold_config = self.config['dataset'].copy()
        fold_config['train'] = f"folds/fold_{fold_num}/train.txt"
        fold_config['val'] = f"folds/fold_{fold_num}/val.txt"
        
        # Save image lists
        train_images = [str(p) for p in [all_images[i] for i in train_idx]]
        val_images = [str(p) for p in [all_images[i] for i in val_idx]]
        
        fold_dir = self.project_path / f"folds/fold_{fold_num}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        
        with open(fold_dir / "train.txt", 'w') as f:
            f.write('\n'.join(train_images))
        
        with open(fold_dir / "val.txt", 'w') as f:
            f.write('\n'.join(val_images))
        
        return fold_config
    
    def train_all_models(self):
        """Train all model sizes"""
        logger.info("Starting multi-model training pipeline...")
        
        all_results = {}
        
        for model_size in self.config['training']['model_sizes']:
            logger.info(f"\n{'='*50}")
            logger.info(f"Training YOLOv8{model_size}")
            logger.info(f"{'='*50}")
            
            # Skip cross-validation for CPU (too slow) or reduce folds
            if self.config['cross_validation']['enabled'] and self.device != 'cpu':
                cv_results = self.run_cross_validation(model_size)
                all_results[f"yolov8{model_size}"] = cv_results
            
            # Train final model on full dataset
            model, metrics = self._train_single_model(model_size, self.config['dataset'], "final")
            self.model_manager.save_model(model, f"yolov8{model_size}_final.pt")
            
            all_results[f"yolov8{model_size}_final"] = metrics
        
        # Save comparison
        comparison_path = self.project_path / "model_comparison.json"
        with open(comparison_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        logger.info("All models trained successfully!")
        return all_results
    
    def _train_single_model(self, model_size: str, data_config: dict, suffix: str):
        """Train a single model"""
        
        # Load model
        model = YOLO(f'yolov8{model_size}.pt')
        
        # Training arguments - CPU OPTIMIZED
        run_name = f"train_{model_size}_{suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Adjust batch size and workers for CPU
        batch_size = self.config['training']['batch_size']
        workers = self.config['training']['workers']
        
        if self.device == 'cpu':
            batch_size = min(batch_size, 8)  # Reduce batch for CPU
            workers = min(workers, 2)        # Reduce workers for CPU
        
        train_args = {
            'data': str(Path(data_config['path']) / data_config['data_yaml']),
            'epochs': self.config['training']['epochs'],
            'batch': batch_size,
            'imgsz': self.config['training']['image_size'],
            'project': str(self.project_path / "runs"),
            'name': run_name,
            'save_period': 10,
            'patience': self.config['training']['patience'],
            'workers': workers,
            'device': self.device,           # FIXED: use self.device
            'half': self.half,               # FIXED: use self.half (False for CPU)
            'optimizer': 'AdamW',
            'lr0': self.config['hyperparameters']['lr0'],
            'lrf': self.config['hyperparameters']['lrf'],
            'weight_decay': self.config['hyperparameters']['weight_decay'],
            'warmup_epochs': self.config['hyperparameters']['warmup_epochs'],
            'cos_lr': self.config['hyperparameters']['cos_lr'],
            'hsv_h': self.config['hyperparameters']['hsv_h'],
            'hsv_s': self.config['hyperparameters']['hsv_s'],
            'hsv_v': self.config['hyperparameters']['hsv_v'],
            'degrees': self.config['hyperparameters']['degrees'],
            'translate': self.config['hyperparameters']['translate'],
            'scale': self.config['hyperparameters']['scale'],
            'shear': self.config['hyperparameters']['shear'],
            'perspective': self.config['hyperparameters']['perspective'],
            'flipud': self.config['hyperparameters']['flipud'],
            'fliplr': self.config['hyperparameters']['fliplr'],
            'mosaic': self.config['training']['augmentation']['mosaic'],
            'mixup': self.config['training']['augmentation']['mixup'],
            'copy_paste': self.config['training']['augmentation']['copy_paste'],
            'plots': True,
            'save': True,
            'val': True,
        }
        
        # Train
        results = model.train(**train_args)
        
        # Extract metrics
        metrics = {
            'model_size': model_size,
            'run_name': run_name,
            'epochs': results.results_dict.get('epoch', 0),
            'mAP50': results.results_dict.get('metrics/mAP50(B)', 0),
            'mAP50-95': results.results_dict.get('metrics/mAP50-95(B)', 0),
            'precision': results.results_dict.get('metrics/precision(B)', 0),
            'recall': results.results_dict.get('metrics/recall(B)', 0),
            'fitness': results.results_dict.get('fitness', 0),
            'params': results.results_dict.get('model/parameters', 0),
            'flops': results.results_dict.get('model/FLOPs', 0)
        }
        
        return model, metrics
    
    def _average_cv_results(self, cv_results):
        """Average cross-validation results"""
        import numpy as np
        
        if not cv_results:
            return {}
        
        avg = {}
        for key in cv_results[0].keys():
            if isinstance(cv_results[0][key], (int, float)):
                values = [r[key] for r in cv_results]
                avg[f"{key}_mean"] = float(np.mean(values))
                avg[f"{key}_std"] = float(np.std(values))
        
        return avg


def main():
    trainer = EnterpriseTrainer()
    results = trainer.train_all_models()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - MODEL COMPARISON")
    print("="*60)
    
    for model_name, metrics in results.items():
        if 'final' in model_name:
            print(f"\n{model_name}:")
            print(f"  mAP50: {metrics['mAP50']:.4f}")
            print(f"  mAP50-95: {metrics['mAP50-95']:.4f}")
            print(f"  Parameters: {metrics['params']:,}")


if __name__ == "__main__":
    main()