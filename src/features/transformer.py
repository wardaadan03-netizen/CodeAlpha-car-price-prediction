import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer, QuantileTransformer
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

class CustomFeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom transformations for car features"""
    
    def __init__(self):
        self.power_transformer = PowerTransformer(method='yeo-johnson')
        self.quantile_transformer = QuantileTransformer(output_distribution='normal')
        self.fitted = False
        
    def fit(self, X: pd.DataFrame, y=None):
        """Fit transformers"""
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        # Fit power transformer on skewed features
        skewed_cols = self._find_skewed_features(X[numeric_cols])
        if skewed_cols:
            self.power_transformer.fit(X[skewed_cols])
        
        self.fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply transformations"""
        if not self.fitted:
            raise ValueError("Transformer not fitted yet")
        
        X_transformed = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        # Log transform for highly skewed features
        skewed_cols = self._find_skewed_features(X[numeric_cols])
        for col in skewed_cols:
            X_transformed[f'{col}_log'] = np.log1p(X[col].clip(lower=0))
        
        # Box-Cox transform for positive features
        positive_cols = [col for col in numeric_cols if (X[col] > 0).all()]
        for col in positive_cols[:5]:  # Limit to top 5
            try:
                X_transformed[f'{col}_boxcox'] = self.power_transformer.fit_transform(X[[col]])
            except:
                pass
        
        return X_transformed
    
    def _find_skewed_features(self, X: pd.DataFrame, threshold: float = 1.0) -> List[str]:
        """Find features with high skewness"""
        skewness = X.skew()
        skewed_cols = skewness[abs(skewness) > threshold].index.tolist()
        return skewed_cols
    
    def create_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create meaningful interaction features"""
        X_interact = X.copy()
        
        # Age × Price interaction
        if 'Car_Age' in X.columns and 'Present_Price' in X.columns:
            X_interact['age_price_interaction'] = X['Car_Age'] * X['Present_Price']
        
        # Mileage × Fuel type interaction (if encoded)
        if 'Kms_Driven' in X.columns and 'Fuel_Type' in X.columns:
            if X['Fuel_Type'].dtype in ['int64', 'float64']:
                X_interact['mileage_fuel_interaction'] = X['Kms_Driven'] * X['Fuel_Type']
        
        # Owner × Age penalty
        if 'Owner' in X.columns and 'Car_Age' in X.columns:
            X_interact['owner_age_penalty'] = X['Owner'] * np.log1p(X['Car_Age'])
        
        logger.info(f"Created {X_interact.shape[1] - X.shape[1]} interaction features")
        return X_interact