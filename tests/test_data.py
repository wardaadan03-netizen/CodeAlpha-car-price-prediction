
# pyrefly: ignore [missing-import]
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocessor import DataPreprocessor
from src.data.validation import DataValidator
from src.data.augmenter import DataAugmenter

class TestDataPipeline:
    """Test data processing components"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing"""
        return pd.DataFrame({
            'Car_Name': ['Toyota Camry', 'Honda Civic'],
            'Year': [2020, 2019],
            'Selling_Price': [20.5, 18.0],
            'Present_Price': [25.0, 22.0],
            'Kms_Driven': [45000, 35000],
            'Fuel_Type': ['Petrol', 'Diesel'],
            'Seller_Type': ['Individual', 'Dealer'],
            'Transmission': ['Automatic', 'Manual'],
            'Owner': [0, 1]
        })
    
    def test_preprocessor_cleaning(self, sample_data):
        """Test data cleaning"""
        preprocessor = DataPreprocessor()
        cleaned_data = preprocessor.clean_data(sample_data)
        
        assert len(cleaned_data) == len(sample_data)
        assert not cleaned_data.isnull().any().any()
    
    def test_data_validator_schema(self, sample_data):
        """Test schema validation"""
        validator = DataValidator()
        is_valid, errors = validator.validate_schema(sample_data)
        
        assert is_valid
        assert len(errors) == 0
    
    def test_data_validator_values(self, sample_data):
        """Test value validation"""
        validator = DataValidator()
        is_valid, errors = validator.validate_values(sample_data)
        
        assert is_valid
    
    def test_augmenter(self, sample_data):
        """Test data augmentation"""
        augmenter = DataAugmenter()
        
        X = sample_data.drop('Selling_Price', axis=1)
        y = sample_data['Selling_Price']
        
        X_aug, y_aug = augmenter.augment_data(X, y, n_augmented=100)
        
        assert len(X_aug) > len(X)
        assert len(y_aug) > len(y)
    
    def test_outlier_detection(self, sample_data):
        """Test outlier detection"""
        validator = DataValidator()
        
        # Add an outlier
        sample_data.loc[0, 'Kms_Driven'] = 1000000
        
        outliers = validator.detect_outliers(sample_data, 'Kms_Driven')
        assert outliers.any()