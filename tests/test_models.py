    
# pyrefly: ignore [missing-import]
import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.ensemble import UltimateCarPriceModel
from src.models.quantile import QuantileRegressor

class TestModels:
    """Test model components"""
    
    @pytest.fixture
    def sample_data(self):
        """Create synthetic data for testing"""
        np.random.seed(42)
        n_samples = 200
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        y = X[:, 0] * 2 + X[:, 1] * 1.5 + np.random.randn(n_samples) * 0.1
        
        return X, y
    
    def test_ensemble_model_training(self, sample_data):
        """Test ensemble model training"""
        X, y = sample_data
        model = UltimateCarPriceModel(use_gpu=False, n_folds=3)
        
        model.fit(X, y)
        
        assert model.meta_model is not None
        assert len(model.models) > 0
    
    def test_ensemble_prediction(self, sample_data):
        """Test ensemble predictions"""
        X, y = sample_data
        
        # Split
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]
        
        model = UltimateCarPriceModel(use_gpu=False)
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(y_test)
        assert predictions.shape == y_test.shape
    
    def test_ensemble_confidence(self, sample_data):
        """Test confidence prediction"""
        X, y = sample_data
        
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]
        
        model = UltimateCarPriceModel(use_gpu=False)
        model.fit(X_train, y_train)
        
        confidence_result = model.predict_with_confidence(X_test)
        
        assert 'mean' in confidence_result
        assert 'std' in confidence_result
        assert 'lower_95' in confidence_result
        assert 'upper_95' in confidence_result
    
    def test_quantile_regression(self, sample_data):
        """Test quantile regression"""
        X, y = sample_data
        
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]
        
        quantile_model = QuantileRegressor(quantiles=[0.1, 0.5, 0.9])
        quantile_model.fit(X_train, y_train)
        
        interval = quantile_model.predict_interval(X_test)
        
        assert 'median' in interval
        assert 'lower_bound' in interval
        assert 'upper_bound' in interval
    
    def test_model_save_load(self, sample_data, tmp_path):
        """Test model saving and loading"""
        X, y = sample_data
        
        model = UltimateCarPriceModel(use_gpu=False)
        model.fit(X[:150], y[:150])
        
        # Save
        save_path = tmp_path / "test_model.pkl"
        model.save_model(str(save_path))
        
        # Load
        loaded_model = UltimateCarPriceModel.load_model(str(save_path))
        
        assert loaded_model is not None