# pyrefly: ignore [missing-import]
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.features.engineer import UltimateFeatureEngineer
from src.features.selector import FeatureSelector
from src.features.transformer import CustomFeatureTransformer

class TestFeatureEngineering:
    """Test feature engineering components"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data with required columns"""
        np.random.seed(42)
        n_samples = 100
        
        return pd.DataFrame({
            'Brand': np.random.choice(['Toyota', 'Honda', 'BMW'], n_samples),
            'Year': np.random.randint(2010, 2024, n_samples),
            'Present_Price': np.random.uniform(5, 50, n_samples),
            'Kms_Driven': np.random.randint(10000, 150000, n_samples),
            'Fuel_Type': np.random.choice(['Petrol', 'Diesel'], n_samples),
            'Seller_Type': np.random.choice(['Individual', 'Dealer'], n_samples),
            'Transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
            'Owner': np.random.randint(0, 3, n_samples),
            'Selling_Price': np.random.uniform(3, 40, n_samples)
        })
    
    def test_feature_engineer_creates_features(self, sample_data):
        """Test feature engineer creates expected features"""
        engineer = UltimateFeatureEngineer()
        df_features = engineer.create_all_features(sample_data)
        
        # Should have more columns than input
        assert df_features.shape[1] > sample_data.shape[1]
        
        # Check for expected new features
        expected_features = ['Car_Age', 'Brand_Premium', 'Depreciation_Factor']
        for feature in expected_features:
            assert feature in df_features.columns
    
    def test_feature_selector(self, sample_data):
        """Test feature selection"""
        X = sample_data.drop('Selling_Price', axis=1)
        y = sample_data['Selling_Price']
        
        # Convert categorical to numeric for testing
        X = pd.get_dummies(X, drop_first=True)
        
        selector = FeatureSelector(n_features=10)
        selected = selector.select_features(X, y)
        
        assert len(selected) <= 10
        assert len(selected) > 0
    
    def test_feature_transformer(self, sample_data):
        """Test feature transformation"""
        transformer = CustomFeatureTransformer()
        
        # Select numeric columns
        X_numeric = sample_data.select_dtypes(include=[np.number])
        
        transformer.fit(X_numeric)
        X_transformed = transformer.transform(X_numeric)
        
        assert X_transformed.shape[0] == X_numeric.shape[0]
    
    def test_remove_multicollinearity(self, sample_data):
        """Test multicollinearity removal"""
        engineer = UltimateFeatureEngineer()
        df_features = engineer.create_all_features(sample_data)
        
        # Add highly correlated feature
        df_features['Highly_Correlated'] = df_features['Present_Price'] * 2 + np.random.normal(0, 0.1, len(df_features))
        
        df_reduced = engineer.remove_multicollinearity(df_features, threshold=0.95)
        
        assert 'Highly_Correlated' not in df_reduced.columns