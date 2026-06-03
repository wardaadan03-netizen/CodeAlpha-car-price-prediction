# src/features/engineer.py (Fixed - Handles NaN values)
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class UltimateFeatureEngineer:
    """Creates advanced features for car price prediction"""
    
    def __init__(self):
        self.brand_premium = {
            'Mercedes': 2.5, 'BMW': 2.4, 'Audi': 2.3, 'Toyota': 1.2,
            'Honda': 1.15, 'Hyundai': 1.0, 'Maruti': 0.9, 'Mahindra': 0.95,
            'Ford': 1.05, 'Volkswagen': 1.1, 'Skoda': 1.08, 'Nissan': 0.95,
            'Renault': 0.88, 'Tata': 0.85, 'MG': 1.1, 'Kia': 1.05
        }
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main orchestrator for feature engineering"""
        df = df.copy()
        
        # Fill any remaining NaN values before feature engineering
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        
        # Basic transforms
        df = self._create_temporal_features(df)
        df = self._create_usage_features(df)
        df = self._create_market_intelligence(df)
        df = self._create_interaction_features(df)
        df = self._create_ratio_features(df)
        
        # Final cleanup - replace any inf or NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(0)
        
        logger.info(f"Created {df.shape[1]} features")
        return df
    
    def _create_temporal_features(self, df):
        current_year = 2024
        df['Car_Age'] = current_year - df['Year']
        df['Car_Age_Squared'] = df['Car_Age'] ** 2
        df['Car_Age_Cubic'] = df['Car_Age'] ** 3
        
        # Logarithmic decay
        df['Log_Depreciation'] = np.log1p(df['Car_Age'])
        
        return df
    
    def _create_usage_features(self, df):
        # Usage intensity metrics
        df['Kms_Per_Year'] = df['Kms_Driven'] / (df['Car_Age'] + 1)
        df['Kms_Per_Year_Log'] = np.log1p(df['Kms_Per_Year'])
        
        # Health indicators
        df['Usage_Health_Score'] = 1 / (df['Kms_Per_Year'] / 20000 + 0.5)
        df['Is_High_Mileage'] = (df['Kms_Driven'] > 100000).astype(int)
        df['Is_Low_Mileage'] = (df['Kms_Driven'] < 30000).astype(int)
        
        # Wear and tear
        df['Wear_Index'] = df['Car_Age'] * (df['Kms_Driven'] / 100000)
        
        return df
    
    def _create_market_intelligence(self, df):
        # Brand value adjustment (handle missing brands)
        df['Brand_Premium'] = df['Brand'].map(self.brand_premium).fillna(1.0)
        df['Brand_Adjusted_Price'] = df['Present_Price'] * df['Brand_Premium']
        
        # Fuel efficiency impact
        fuel_multiplier = {'Petrol': 0.95, 'Diesel': 1.05, 'CNG': 1.10}
        df['Fuel_Type_Multiplier'] = df['Fuel_Type'].map(fuel_multiplier).fillna(1.0)
        
        # Transmission premium
        df['Transmission_Premium'] = np.where(df['Transmission'] == 'Automatic', 1.12, 1.0)
        
        # Seller type effect
        df['Seller_Type_Discount'] = np.where(df['Seller_Type'] == 'Individual', 0.92, 1.0)
        
        return df
    
    def _create_interaction_features(self, df):
        # Age × Brand interaction
        df['Brand_Age_Interaction'] = df['Brand_Premium'] * df['Car_Age']
        
        # Mileage × Fuel type
        df['Mileage_Fuel_Interaction'] = df['Kms_Driven'] * df['Fuel_Type_Multiplier']
        
        # Age × Owner interaction
        df['Owner_Age_Penalty'] = df['Owner'] * np.log1p(df['Car_Age'])
        
        # Price × Brand synergy
        df['Price_Brand_Synergy'] = df['Present_Price'] * df['Brand_Premium']
        
        return df
    
    def _create_ratio_features(self, df):
        # Value ratios (handle division by zero)
        df['Price_to_Age_Ratio'] = df['Present_Price'] / (df['Car_Age'] + 1)
        df['Price_to_Kms_Ratio'] = df['Present_Price'] / (df['Kms_Driven'] / 1000 + 1)
        df['Kms_to_Age_Ratio'] = df['Kms_Driven'] / (df['Car_Age'] + 1)
        
        # Value retention index
        df['Value_Retention_Index'] = df['Present_Price'] / (df['Present_Price'] * np.exp(-0.1 * df['Car_Age']) + 0.01)
        
        return df
    
    def remove_multicollinearity(self, df, threshold=0.95):
        """Remove highly correlated features"""
        df = df.copy()
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Handle NaN in correlation
        numeric_df = numeric_df.fillna(0)
        
        corr_matrix = numeric_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        df_reduced = df.drop(columns=to_drop)
        
        logger.info(f"Removed {len(to_drop)} highly correlated features")
        return df_reduced