"""
Master Pipeline Orchestrator
Runs the complete project workflow
"""

import yaml
import json
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('project.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProjectOrchestrator:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.project_path = Path(self.config['project']['name'])
        
    def run_full_pipeline(self):
        """Execute complete pipeline"""
        logger.info("=== STARTING FULL PIPELINE ===")
        
        # Import here to avoid circular imports
        from train import EnterpriseTrainer
        from evaluate import EnterpriseEvaluator
        from utils.visualizer import PublicationVisualizer
        
        # Phase 1: Training
        logger.info("Phase 1: Training models...")
        trainer = EnterpriseTrainer()
        training_results = trainer.train_all_models()
        
        # Phase 2: Evaluation
        logger.info("Phase 2: Evaluating models...")
        evaluator = EnterpriseEvaluator()
        eval_results, best_model = evaluator.evaluate_all_models()
        
        # Phase 3: Visualization
        logger.info("Phase 3: Creating visualizations...")
        visualizer = PublicationVisualizer(self.config)
        visualizer.plot_model_comparison(eval_results)
        
        # Phase 4: Save report
        logger.info("Phase 4: Generating report...")
        report = {
            'timestamp': datetime.now().isoformat(),
            'training_results': training_results,
            'evaluation_results': eval_results,
            'best_model': best_model
        }
        
        with open(self.project_path / "final_report.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info("=== PIPELINE COMPLETE ===")
        logger.info(f"Best Model: {best_model[0]} | mAP50: {best_model[1]:.4f}")
        
        return report


if __name__ == "__main__":
    orchestrator = ProjectOrchestrator()
    orchestrator.run_full_pipeline()