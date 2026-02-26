"""
Utility functions for the BioMedical NER & RE pipeline
"""
import yaml
import logging
from pathlib import Path
from typing import Dict, Any

def setup_logging(name: str = __name__, level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    
    if not config_file.exists():
        # Try alternative paths
        alternative_paths = [
            Path(__file__).parent.parent / "config" / "config.yaml",
            Path.cwd() / "config" / "config.yaml"
        ]
        
        for alt_path in alternative_paths:
            if alt_path.exists():
                config_file = alt_path
                break
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    return config

def normalize_text(text: str, lowercase: bool = False) -> str:
    """Normalize text for processing"""
    import re
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Optional lowercase
    if lowercase:
        text = text.lower()
    
    return text.strip()

logger = setup_logging()
