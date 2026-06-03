import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class QuantileRegressor(BaseEstimator, RegressorMixin):
    """Quantile regression for prediction intervals"""
    
    def __init__(self, quantiles: List[float] = [0.025, 0.25, 0.5, 0.75, 0.975],
                 n_estimators: int = 500, learning_rate: float = 0.05):
        self.quantiles = quantiles
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.models = {}
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train separate model for each quantile"""
        
        for q in self.quantiles:
            logger.info(f"Training quantile model for q={q}")
            model = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                loss='quantile',
                alpha=q,
                random_state=42
            )
            model.fit(X, y)
            self.models[q] = model
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict median (q=0.5)"""
        return self.models[0.5].predict(X)
    
    def predict_interval(self, X: np.ndarray, confidence: float = 0.95) -> Dict:
        """Predict with confidence intervals"""
        
        # Get lower and upper quantiles
        lower_q = (1 - confidence) / 2
        upper_q = 1 - lower_q
        
        # Find closest quantiles
        lower_key = min(self.quantiles, key=lambda x: abs(x - lower_q))
        upper_key = min(self.quantiles, key=lambda x: abs(x - upper_q))
        
        lower_pred = self.models[lower_key].predict(X)
        upper_pred = self.models[upper_key].predict(X)
        median_pred = self.models[0.5].predict(X)
        
        return {
            'median': median_pred,
            'lower_bound': lower_pred,
            'upper_bound': upper_pred,
            'interval_width': upper_pred - lower_pred,
            'confidence': confidence
        }
    
    def prediction_variance(self, X: np.ndarray) -> np.ndarray:
        """Estimate prediction variance"""
        all_predictions = []
        
        for q in self.quantiles:
            pred = self.models[q].predict(X)
            all_predictions.append(pred)
        
        all_predictions = np.array(all_predictions)
        variance = np.var(all_predictions, axis=0)
        
        return variance