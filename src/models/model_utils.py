import joblib
import pickle
import os
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class ModelUtils:
    """Utility functions for model management"""
    
    @staticmethod
    def save_model(model: Any, filepath: str, model_type: str = "joblib"):
        """Save model to file"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            if model_type == "joblib":
                joblib.dump(model, filepath)
            elif model_type == "pickle":
                with open(filepath, 'wb') as f:
                    pickle.dump(model, f)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            logger.info(f"✅ Model saved to {filepath}")
            return True
        except Exception as e:
            logger.error(f"❌ Error saving model: {e}")
            return False
    
    @staticmethod
    def load_model(filepath: str, model_type: str = "joblib") -> Optional[Any]:
        """Load model from file"""
        try:
            if not os.path.exists(filepath):
                logger.error(f"❌ Model file not found: {filepath}")
                return None
            
            if model_type == "joblib":
                model = joblib.load(filepath)
            elif model_type == "pickle":
                with open(filepath, 'rb') as f:
                    model = pickle.load(f)
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            logger.info(f"✅ Model loaded from {filepath}")
            return model
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return None
    
    @staticmethod
    def check_model_files(model_paths: Dict[str, str]) -> Dict[str, bool]:
        """Check if model files exist"""
        status = {}
        for model_name, filepath in model_paths.items():
            status[model_name] = os.path.exists(filepath)
        return status
    
    @staticmethod
    def get_model_info(filepath: str) -> Dict[str, Any]:
        """Get information about a model file"""
        try:
            if not os.path.exists(filepath):
                return {"exists": False}
            
            stat = os.stat(filepath)
            return {
                "exists": True,
                "size_bytes": stat.st_size,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified": stat.st_mtime
            }
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {"exists": False, "error": str(e)}
