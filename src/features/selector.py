# src/features/selector.py (Fixed - Handles zero variance columns)
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
import logging

logger = logging.getLogger(__name__)

class FeatureSelector:
    """Multi-strategy feature selection with error handling"""
    
    def __init__(self, n_features: int = 50):
        self.n_features = n_features
        self.selected_features = None
        self.feature_scores = {}
        
    def select_features(self, X: pd.DataFrame, y: pd.Series) -> list:
        """Apply multiple selection methods with error handling"""
        
        # Remove constant features (zero variance)
        X = self._remove_constant_features(X)
        
        # Remove features with NaN or Inf
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.dropna(axis=1, how='any')
        
        # Check if we have enough features
        if X.shape[1] == 0:
            logger.warning("No valid features after cleaning! Returning original features.")
            return []
        
        try:
            # Method 1: Correlation-based
            corr_features = self._correlation_selection(X, y)
        except Exception as e:
            logger.warning(f"Correlation selection failed: {e}")
            corr_features = []
        
        try:
            # Method 2: Mutual information
            mi_features = self._mutual_information_selection(X, y)
        except Exception as e:
            logger.warning(f"Mutual information selection failed: {e}")
            mi_features = []
        
        try:
            # Method 3: Model-based (Random Forest)
            rf_features = self._random_forest_selection(X, y)
        except Exception as e:
            logger.warning(f"Random forest selection failed: {e}")
            rf_features = []
        
        # Combine all methods
        all_selected = set(corr_features + mi_features + rf_features)
        
        # If no features selected, take top features by variance
        if len(all_selected) == 0:
            logger.warning("No features selected by any method. Using top features by variance.")
            variances = X.var()
            all_selected = variances.nlargest(min(self.n_features, len(variances))).index.tolist()
        
        # Limit to n_features
        self.selected_features = list(all_selected)[:self.n_features]
        
        logger.info(f"Selected {len(self.selected_features)} features out of {X.shape[1]}")
        return self.selected_features
    
    def _remove_constant_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove features with zero or near-zero variance"""
        X = X.copy()
        
        # Remove columns with constant values
        constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
        if constant_cols:
            logger.info(f"Removing {len(constant_cols)} constant features: {constant_cols[:5]}...")
            X = X.drop(columns=constant_cols)
        
        # Remove columns with very low variance (optional)
        variances = X.var()
        low_var_cols = variances[variances < 0.01].index.tolist()
        if low_var_cols:
            logger.info(f"Removing {len(low_var_cols)} low variance features")
            X = X.drop(columns=low_var_cols)
        
        return X
    
    def _correlation_selection(self, X: pd.DataFrame, y: pd.Series) -> list:
        """Select features based on correlation with target"""
        # Handle NaN in correlations
        X_clean = X.fillna(0)
        y_clean = y.fillna(y.median())
        
        correlations = X_clean.corrwith(y_clean).abs()
        correlations = correlations.dropna()
        
        if len(correlations) == 0:
            return []
        
        correlations = correlations.sort_values(ascending=False)
        n_select = min(self.n_features // 3, len(correlations))
        top_features = correlations.head(n_select).index.tolist()
        
        return top_features
    
    def _mutual_information_selection(self, X: pd.DataFrame, y: pd.Series) -> list:
        """Select features using mutual information"""
        # Prepare data
        X_clean = X.fillna(0)
        y_clean = y.fillna(y.median())
        
        # Discretize y for mutual info (if needed)
        from sklearn.preprocessing import KBinsDiscretizer
        discretizer = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='quantile')
        y_discrete = discretizer.fit_transform(y_clean.values.reshape(-1, 1)).ravel()
        
        # Calculate mutual information
        try:
            mi_scores = mutual_info_regression(X_clean, y_clean, random_state=42)
            mi_scores = np.nan_to_num(mi_scores)  # Replace NaN with 0
            
            # Get top features
            top_indices = np.argsort(mi_scores)[-self.n_features // 3:]
            return X_clean.columns[top_indices].tolist()
        except Exception as e:
            logger.warning(f"Mutual info calculation failed: {e}")
            return []
    
    def _random_forest_selection(self, X: pd.DataFrame, y: pd.Series) -> list:
        """Select features using Random Forest importance"""
        # Prepare data
        X_clean = X.fillna(0)
        y_clean = y.fillna(y.median())
        
        try:
            rf = RandomForestRegressor(
                n_estimators=50,  # Reduced for speed
                random_state=42,
                n_jobs=-1
            )
            rf.fit(X_clean, y_clean)
            
            # Get feature importance
            importances = rf.feature_importances_
            importances = np.nan_to_num(importances)
            
            # Select top features
            n_select = min(self.n_features // 3, len(importances))
            top_indices = np.argsort(importances)[-n_select:]
            return X_clean.columns[top_indices].tolist()
        except Exception as e:
            logger.warning(f"Random forest selection failed: {e}")
            return []
    
    def get_feature_importance_report(self) -> pd.DataFrame:
        """Generate feature importance report"""
        if not self.feature_scores:
            return pd.DataFrame()
        
        report = pd.DataFrame([
            {'feature': feat, 'selection_count': count}
            for feat, count in self.feature_scores.items()
        ]).sort_values('selection_count', ascending=False)
        
        return report