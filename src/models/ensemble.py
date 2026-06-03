import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
# pyrefly: ignore [missing-import]
from xgboost import XGBRegressor
# pyrefly: ignore [missing-import]
from lightgbm import LGBMRegressor
# pyrefly: ignore [missing-import]
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold, cross_val_predict
# pyrefly: ignore [missing-import]
import joblib
import logging

logger = logging.getLogger(__name__)

class UltimateCarPriceModel:
    def __init__(self, use_gpu=True, n_folds=5):
        self.use_gpu = use_gpu
        self.n_folds = n_folds
        self.models = self._init_models()
        self.meta_model = None
        
    def _init_models(self):
        return {
            'xgb': XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.05,
                                random_state=42, verbosity=0),
            'lgbm': LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1),
            'catboost': CatBoostRegressor(iterations=300, depth=7, verbose=False, random_seed=42),
            'rf': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        }
    
    def fit(self, X, y):
        # Generate OOF predictions
        oof_preds = np.zeros((X.shape[0], len(self.models)))
        
        for i, (name, model) in enumerate(self.models.items()):
            logger.info(f"Training {name}")
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
            oof_preds[:, i] = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
            model.fit(X, y)
        
        # Train meta-model
        self.meta_model = Ridge(alpha=1.0)
        self.meta_model.fit(oof_preds, y)
        logger.info("Ensemble training complete")
        return self
    
    def predict(self, X):
        base_preds = np.zeros((X.shape[0], len(self.models)))
        for i, (name, model) in enumerate(self.models.items()):
            base_preds[:, i] = model.predict(X)
        return self.meta_model.predict(base_preds)
    
    def predict_with_confidence(self, X, n_iterations=50):
        predictions = []
        for _ in range(n_iterations):
            pred = self.predict(X)
            noise = np.random.normal(0, pred.std() * 0.05, pred.shape)
            predictions.append(pred + noise)
        predictions = np.array(predictions)
        return {
            'mean': predictions.mean(axis=0),
            'std': predictions.std(axis=0),
            'lower_95': np.percentile(predictions, 2.5, axis=0),
            'upper_95': np.percentile(predictions, 97.5, axis=0),
            'confidence_score': 1 / (1 + predictions.std(axis=0))
        }
    
    def save_model(self, path):
        joblib.dump(self, path)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load_model(cls, path):
        return joblib.load(path)