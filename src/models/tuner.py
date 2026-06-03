import numpy as np
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
# pyrefly: ignore [missing-import]
from xgboost import XGBRegressor
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class HyperparameterTuner:
    """Automated hyperparameter tuning"""
    
    def __init__(self, model_type: str = 'xgboost', n_iter: int = 50, cv: int = 5):
        self.model_type = model_type
        self.n_iter = n_iter
        self.cv = cv
        self.best_params = None
        self.best_score = None
        
    def tune(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Run hyperparameter search"""
        
        if self.model_type == 'xgboost':
            param_dist = {
                'n_estimators': [100, 300, 500, 700],
                'max_depth': [3, 5, 7, 9, 11],
                'learning_rate': [0.01, 0.05, 0.1, 0.15],
                'subsample': [0.6, 0.7, 0.8, 0.9],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
                'min_child_weight': [1, 3, 5],
                'gamma': [0, 0.1, 0.2]
            }
            model = XGBRegressor(random_state=42, verbosity=0)
            
        elif self.model_type == 'random_forest':
            param_dist = {
                'n_estimators': [100, 200, 500, 1000],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['auto', 'sqrt', 'log2']
            }
            model = RandomForestRegressor(random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Random search
        random_search = RandomizedSearchCV(
            model, param_distributions=param_dist,
            n_iter=self.n_iter, cv=self.cv,
            scoring='r2', n_jobs=-1,
            random_state=42, verbose=1
        )
        
        logger.info(f"Starting hyperparameter tuning for {self.model_type}")
        random_search.fit(X, y)
        
        self.best_params = random_search.best_params_
        self.best_score = random_search.best_score_
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best score: {self.best_score:.4f}")
        
        return self.best_params
    
    def get_tuning_report(self) -> Dict:
        """Generate tuning report"""
        return {
            'model_type': self.model_type,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_iterations': self.n_iter,
            'cv_folds': self.cv
        }