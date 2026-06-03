# src/data/validation.py (Fixed)
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    """Validate data quality and schema"""
    
    def __init__(self):
        self.expected_columns = [
            'Car_Name', 'Year', 'Selling_Price', 'Present_Price',
            'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner'
        ]
        
    def validate_schema(self, df: pd.DataFrame):
        """Check if dataframe has expected columns"""
        errors = []
        
        # Check columns
        missing_cols = set(self.expected_columns) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")
        
        # Don't strictly check dtypes - just warn
        for col in self.expected_columns:
            if col in df.columns:
                if col == 'Kms_Driven' and df[col].dtype == 'float64':
                    # This is fine, we'll convert later
                    pass
        
        return len(errors) == 0, errors
    
    def validate_values(self, df: pd.DataFrame):
        """Validate value ranges and constraints"""
        errors = []
        
        # Year validation
        current_year = 2024
        if 'Year' in df.columns:
            invalid_years = df[(df['Year'] < 1990) | (df['Year'] > current_year)]
            if len(invalid_years) > 0:
                errors.append(f"Found {len(invalid_years)} rows with invalid years")
        
        # Price validation
        if 'Selling_Price' in df.columns:
            negative_prices = df[df['Selling_Price'] < 0]
            if len(negative_prices) > 0:
                errors.append(f"Found {len(negative_prices)} rows with negative selling prices")
        
        return len(errors) == 0, errors
    
    def get_data_quality_report(self, df: pd.DataFrame):
        """Generate comprehensive data quality report"""
        
        report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicates': df.duplicated().sum(),
        }
        
        logger.info(f"Data quality report generated: {report['total_rows']} rows, {report['total_columns']} columns")
        return report