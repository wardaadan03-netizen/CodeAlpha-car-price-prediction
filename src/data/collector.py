import pandas as pd
import numpy as np
import requests
from typing import Dict, List
import time
import json

class CarDataCollector:
    """Collects data from multiple sources including real-time APIs"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.cache = {}
        
    def _load_config(self, path):
        import yaml
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    
    def collect_kaggle_data(self, dataset_path: str) -> pd.DataFrame:
        """Load base Kaggle dataset"""
        df = pd.read_csv(dataset_path)
        print(f"Loaded {len(df)} records from Kaggle")
        return df
    
    def enrich_with_external_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add economic indicators and market trends"""
        
        # Simulate API calls (in production, use real APIs)
        economic_data = {
            'fuel_price_index': np.random.normal(1.2, 0.1, len(df)),
            'inflation_rate': np.random.uniform(2.0, 6.0, len(df)),
            'interest_rate': np.random.uniform(4.0, 8.0, len(df)),
            'used_car_demand_index': np.random.uniform(0.8, 1.5, len(df))
        }
        
        for col, values in economic_data.items():
            df[col] = values
        
        print(" Added economic indicators")
        return df
    
    def scrape_market_prices(self, brand: str, model: str, year: int) -> Dict:
        """Scrape current market prices (simulated)"""
        # In production: implement actual scraping
        time.sleep(0.5)  # Respect rate limits
        return {
            'current_market_price': np.random.uniform(5000, 50000),
            'listing_days': np.random.randint(1, 90),
            'price_trend': np.random.uniform(-0.15, 0.15)
        }
    
    def create_synthetic_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate realistic synthetic data for augmentation"""
        np.random.seed(42)
        
        synthetic_df = pd.DataFrame({
            'Brand': np.random.choice(['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Mahindra', 
                                      'Ford', 'BMW', 'Mercedes', 'Audi'], n_samples),
            'Year': np.random.randint(2005, 2024, n_samples),
            'Present_Price': np.random.uniform(2, 50, n_samples),
            'Kms_Driven': np.random.randint(1000, 200000, n_samples),
            'Fuel_Type': np.random.choice(['Petrol', 'Diesel', 'CNG'], n_samples),
            'Seller_Type': np.random.choice(['Dealer', 'Individual'], n_samples),
            'Transmission': np.random.choice(['Manual', 'Automatic'], n_samples),
            'Owner': np.random.randint(0, 3, n_samples),
            'Mileage_kmpl': np.random.uniform(10, 25, n_samples),
            'Engine_CC': np.random.choice([800, 1000, 1200, 1500, 2000, 2500, 3000], n_samples),
            'Max_Power_bhp': np.random.uniform(40, 300, n_samples),
            'Seats': np.random.choice([4,5,6,7,8], n_samples)
        })
        
        # Generate realistic selling price (target)
        synthetic_df['Selling_Price'] = (
            synthetic_df['Present_Price'] * 0.7 +
            np.exp(-0.1 * (2024 - synthetic_df['Year'])) * 5 +
            -0.0001 * synthetic_df['Kms_Driven'] +
            np.random.normal(0, 1, n_samples)
        )
        synthetic_df['Selling_Price'] = synthetic_df['Selling_Price'].clip(0.5, 50)
        
        print(f"Generated {n_samples} synthetic records")
        return synthetic_df