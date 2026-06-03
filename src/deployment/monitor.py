import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import json
import logging
from collections import deque

logger = logging.getLogger(__name__)

class ModelMonitor:
    """Monitor model performance and detect drift"""
    
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.predictions = deque(maxlen=window_size)
        self.actuals = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        self.metrics_history = []
        
    def log_prediction(self, prediction: float, actual: Optional[float] = None, 
                       features: Optional[Dict] = None):
        """Log a single prediction"""
        
        self.predictions.append(prediction)
        self.timestamps.append(datetime.now())
        
        if actual is not None:
            self.actuals.append(actual)
        
        # Calculate recent metrics
        if len(self.actuals) > 100:
            recent_metrics = self._calculate_recent_metrics()
            self.metrics_history.append({
                'timestamp': datetime.now(),
                'metrics': recent_metrics
            })
    
    def _calculate_recent_metrics(self) -> Dict:
        """Calculate metrics on recent data"""
        
        preds = list(self.predictions)[-100:]
        acts = list(self.actuals)[-100:] if len(self.actuals) >= 100 else []
        
        if not acts:
            return {}
        
        errors = np.array(acts) - np.array(preds[:len(acts)])
        
        return {
            'mae': np.mean(np.abs(errors)),
            'rmse': np.sqrt(np.mean(errors**2)),
            'mape': np.mean(np.abs(errors / np.array(acts))) * 100,
            'bias': np.mean(errors),
            'std_error': np.std(errors)
        }
    
    def detect_data_drift(self, current_batch: pd.DataFrame, 
                          reference_batch: pd.DataFrame) -> Dict:
        """Detect drift in input features"""
        
        drift_report = {}
        
        for col in current_batch.columns:
            if current_batch[col].dtype in ['float64', 'int64']:
                # Kolmogorov-Smirnov test for numerical features
                from scipy.stats import ks_2samp
                ks_stat, p_value = ks_2samp(
                    reference_batch[col].dropna(),
                    current_batch[col].dropna()
                )
                drift_report[col] = {
                    'ks_statistic': ks_stat,
                    'p_value': p_value,
                    'drift_detected': p_value < 0.05
                }
        
        drift_rate = sum(1 for v in drift_report.values() if v['drift_detected']) / len(drift_report)
        
        return {
            'feature_drift': drift_report,
            'overall_drift_rate': drift_rate,
            'alert': drift_rate > 0.3  # Alert if >30% features have drifted
        }
    
    def get_monitoring_report(self) -> Dict:
        """Generate comprehensive monitoring report"""
        
        if not self.metrics_history:
            return {'status': 'insufficient_data'}
        
        recent_metrics = self.metrics_history[-1]['metrics']
        
        # Calculate trends
        if len(self.metrics_history) > 10:
            recent_mae = [m['metrics'].get('mae', 0) for m in self.metrics_history[-10:]]
            mae_trend = 'increasing' if recent_mae[-1] > recent_mae[0] else 'decreasing'
        else:
            mae_trend = 'stable'
        
        return {
            'status': 'healthy',
            'recent_metrics': recent_metrics,
            'total_predictions': len(self.predictions),
            'total_actuals': len(self.actuals),
            'mae_trend': mae_trend,
            'alert_triggered': recent_metrics.get('mape', 0) > 20,  # Alert if MAPE > 20%
            'timestamp': datetime.now().isoformat()
        }
    
    def save_report(self, path: str = "reports/monitoring_report.json"):
        """Save monitoring report to disk"""
        
        report = self.get_monitoring_report()
        with open(path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Monitoring report saved to {path}")