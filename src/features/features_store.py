import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Optional
import hashlib
import logging

logger = logging.getLogger(__name__)

class FeatureStore:
    """Manage, version, and serve features"""
    
    def __init__(self, store_path: str = "data/feature_store/"):
        self.store_path = store_path
        self.feature_registry = {}
        self._load_registry()
        
    def _load_registry(self):
        """Load feature registry from disk"""
        import os
        os.makedirs(self.store_path, exist_ok=True)
        
        registry_path = f"{self.store_path}/registry.json"
        if os.path.exists(registry_path):
            with open(registry_path, 'r') as f:
                self.feature_registry = json.load(f)
    
    def _save_registry(self):
        """Save feature registry"""
        with open(f"{self.store_path}/registry.json", 'w') as f:
            json.dump(self.feature_registry, f, indent=2)
    
    def register_feature(self, name: str, description: str, 
                        feature_engineer_func, dependencies: List[str] = None):
        """Register a new feature transformation"""
        
        feature_id = hashlib.md5(f"{name}_{datetime.now()}".encode()).hexdigest()[:8]
        
        self.feature_registry[feature_id] = {
            'name': name,
            'description': description,
            'dependencies': dependencies or [],
            'created_at': datetime.now().isoformat(),
            'version': len(self.feature_registry) + 1
        }
        
        self._save_registry()
        logger.info(f"Feature '{name}' registered with ID: {feature_id}")
        return feature_id
    
    def get_feature_importance_over_time(self, model_path: str) -> pd.DataFrame:
        """Track feature importance across model versions"""
        
        # pyrefly: ignore [missing-import]
        import joblib
        model = joblib.load(model_path)
        
        if hasattr(model, 'get_feature_importance_df'):
            importance_df = model.get_feature_importance_df()
            importance_df['timestamp'] = datetime.now()
            return importance_df
        
        return None
    
    def create_feature_catalog(self) -> pd.DataFrame:
        """Create a searchable feature catalog"""
        
        catalog_data = []
        for fid, info in self.feature_registry.items():
            catalog_data.append({
                'feature_id': fid,
                'name': info['name'],
                'description': info['description'],
                'created_at': info['created_at'],
                'version': info['version']
            })
        
        return pd.DataFrame(catalog_data)
    
    def compute_feature_correlation_matrix(self, df: pd.DataFrame, 
                                          threshold: float = 0.8) -> Dict:
        """Compute and analyze feature correlations"""
        
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        # Find highly correlated features
        high_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > threshold:
                    high_corr.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j]
                    })
        
        return {
            'full_matrix': corr_matrix.to_dict(),
            'high_correlations': high_corr,
            'avg_correlation': corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean()
        }