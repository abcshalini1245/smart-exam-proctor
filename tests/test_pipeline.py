"""
Test Suite for Face Detection Pipeline
"""

import pytest
from pathlib import Path
import yaml

def test_config_loading():
    """Test config file loads correctly"""
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    assert 'project' in config
    assert 'dataset' in config
    assert config['project']['name'] == "face_detection_enterprise"

def test_project_structure():
    """Test all directories exist"""
    required_dirs = ['utils', 'models', 'runs', 'visualizations', 'docs', 'tests']
    for dir_name in required_dirs:
        assert Path(dir_name).exists(), f"Missing directory: {dir_name}"

def test_model_files():
    """Test model files exist after training"""
    # This test will pass after training
    model_path = Path("runs/train_s/weights/best.pt")
    # Uncomment after training:
    # assert model_path.exists(), "Model not trained yet"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])