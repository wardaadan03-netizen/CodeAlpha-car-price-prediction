# src/evaluation/explainer.py (Fixed - Works with custom ensemble)
# pyrefly: ignore [missing-import]
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

class ModelExplainer:
    """Explain model predictions - works with custom models"""
    
    def __init__(self, model, X_train, feature_names):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.explainer = None
        
        # Try to create SHAP explainer (works for single models)
        try:
            # Try to extract base model if it's an ensemble
            if hasattr(model, 'models') and 'xgb' in model.models:
                # Use XGBoost model from ensemble
                base_model = model.models['xgb']
                self.explainer = shap.TreeExplainer(base_model)
                logger.info("✅ Created SHAP explainer using XGBoost base model")
            elif hasattr(model, 'model'):
                self.explainer = shap.TreeExplainer(model.model)
                logger.info("✅ Created SHAP explainer using base model")
            else:
                logger.warning("⚠️ Cannot create SHAP explainer, using KernelExplainer fallback")
                # Use a subset of data for KernelExplainer (faster)
                background = X_train[:100] if len(X_train) > 100 else X_train
                self.explainer = shap.KernelExplainer(self._predict_wrapper, background)
        except Exception as e:
            logger.warning(f"SHAP explainer creation failed: {e}")
            self.explainer = None
    
    def _predict_wrapper(self, X):
        """Wrapper for SHAP KernelExplainer"""
        try:
            # Try direct prediction
            if hasattr(self.model, 'predict'):
                return self.model.predict(X)
            else:
                return np.zeros(len(X))
        except Exception as e:
            logger.error(f"Prediction wrapper failed: {e}")
            return np.zeros(len(X))
    
    def explain_prediction_shap(self, X_sample):
        """SHAP explanation for a single prediction"""
        if self.explainer is None:
            return {'error': 'SHAP explainer not available'}
        
        try:
            shap_values = self.explainer.shap_values(X_sample)
            return {
                'base_value': float(self.explainer.expected_value) if hasattr(self.explainer, 'expected_value') else 0,
                'shap_values': shap_values[0].tolist() if len(shap_values.shape) > 1 else shap_values.tolist(),
                'features': self.feature_names,
                'feature_values': X_sample[0].tolist()
            }
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return {'error': str(e)}
    
    def plot_shap_summary(self, X_sample, save_path=None):
        """Create SHAP summary plot"""
        if self.explainer is None:
            logger.warning("Cannot create SHAP plot - explainer not available")
            return
        
        try:
            # Limit to 100 samples for performance
            X_sample_subset = X_sample[:100] if len(X_sample) > 100 else X_sample
            shap_values = self.explainer.shap_values(X_sample_subset)
            
            plt.figure(figsize=(12, 8))
            
            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            shap.summary_plot(shap_values, X_sample_subset, 
                            feature_names=self.feature_names, show=False)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"SHAP summary plot saved to {save_path}")
            plt.show()
        except Exception as e:
            logger.error(f"SHAP plot failed: {e}")
    
    def get_feature_importance(self, X_sample):
        """Get feature importance from SHAP"""
        if self.explainer is None:
            return pd.DataFrame()
        
        try:
            shap_values = self.explainer.shap_values(X_sample[:100])
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': mean_abs_shap
            }).sort_values('importance', ascending=False)
            
            return importance_df
        except Exception as e:
            logger.error(f"Feature importance calculation failed: {e}")
            return pd.DataFrame()