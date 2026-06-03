# src/data/preprocessor.py (Fixed - No FutureWarnings)
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Handle all data preprocessing tasks"""
    
    def __init__(self, scaler_type: str = 'robust'):
        self.scaler_type = scaler_type
        self.scaler = RobustScaler()
        self.fitted = False
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare data"""
        df = df.copy()
        
        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_len - len(df)} duplicate rows")
        
        # Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df)
        missing_after = df.isnull().sum().sum()
        logger.info(f"Handled {missing_before - missing_after} missing values")
        
        # Fix data types
        df = self._fix_data_types(df)
        
        # Remove outliers
        df = self._remove_outliers(df)
        
        logger.info(f"After cleaning: {len(df)} records")
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Smart missing value imputation"""
        df = df.copy()
        
        # Numerical columns - median imputation
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # Categorical columns - mode imputation
        cat_cols = df.select_dtypes(include=['object']).columns
        for col in cat_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                df[col] = df[col].fillna(mode_val)
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame, threshold: float = 3) -> pd.DataFrame:
        """Remove outliers using IQR method"""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Cap outliers instead of removing
            df[col] = df[col].clip(lower_bound, upper_bound)
        
        return df
    
    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure correct data types"""
        df = df.copy()
        
        # Convert year to int
        if 'Year' in df.columns:
            df['Year'] = df['Year'].astype(int)
        
        # Convert prices to float
        price_cols = ['Selling_Price', 'Present_Price']
        for col in price_cols:
            if col in df.columns:
                df[col] = df[col].astype(float)
        
        # Convert kms to int (handle float conversion)
        if 'Kms_Driven' in df.columns:
            df['Kms_Driven'] = df['Kms_Driven'].fillna(0).astype(int)
        
        return df
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Scale features"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.fitted = True
        else:
            if not self.fitted:
                raise ValueError("Scaler not fitted yet. Call with fit=True first.")
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def save(self, path: str):
        """Save preprocessor"""
        # pyrefly: ignore [missing-import]
        import joblib
        joblib.dump({
            'scaler': self.scaler,
            'scaler_type': self.scaler_type,
            'fitted': self.fitted
        }, path)
        logger.info(f"Preprocessor saved to {path}")
    
    def load(self, path: str):
        """Load preprocessor"""
        # pyrefly: ignore [missing-import]
        import joblib
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.scaler_type = data['scaler_type']
        self.fitted = data['fitted']
        logger.info(f"Preprocessor loaded from {path}")