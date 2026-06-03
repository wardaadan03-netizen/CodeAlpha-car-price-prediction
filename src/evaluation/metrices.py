import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict

class CustomMetrics:
    """Additional regression metrics"""
    
    @staticmethod
    def mean_absolute_percentage_error(y_true, y_pred):
        """MAPE metric"""
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    @staticmethod
    def symmetric_mean_absolute_percentage_error(y_true, y_pred):
        """SMAPE metric"""
        return 100 * np.mean(
            2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred))
        )
    
    @staticmethod
    def root_mean_squared_log_error(y_true, y_pred):
        """RMSLE metric"""
        return np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
    
    @staticmethod
    def mean_squared_log_error(y_true, y_pred):
        """MSLE metric"""
        return np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)
    
    @staticmethod
    def median_absolute_error(y_true, y_pred):
        """MedAE metric"""
        return np.median(np.abs(y_true - y_pred))
    
    @staticmethod
    def explained_variance_score(y_true, y_pred):
        """Explained variance"""
        return 1 - np.var(y_true - y_pred) / np.var(y_true)
    
    @staticmethod
    def calculate_all_metrics(y_true, y_pred) -> Dict:
        """Calculate comprehensive metrics"""
        
        return {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred),
            'MAPE': CustomMetrics.mean_absolute_percentage_error(y_true, y_pred),
            'SMAPE': CustomMetrics.symmetric_mean_absolute_percentage_error(y_true, y_pred),
            'RMSLE': CustomMetrics.root_mean_squared_log_error(y_true, y_pred),
            'MedAE': CustomMetrics.median_absolute_error(y_true, y_pred),
            'Explained_Variance': CustomMetrics.explained_variance_score(y_true, y_pred)
        }