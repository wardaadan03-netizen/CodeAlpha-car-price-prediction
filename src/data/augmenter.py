import pandas as pd
import numpy as np
from sklearn.utils import resample
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class DataAugmenter:
    """Augment training data for better generalization"""
    
    def __init__(self, noise_std: float = 0.02):
        self.noise_std = noise_std
        
    def augment_data(self, X: pd.DataFrame, y: pd.Series, 
                     n_augmented: int = 1000) -> Tuple[pd.DataFrame, pd.Series]:
        """Create augmented dataset"""
        
        X_aug = X.copy()
        y_aug = y.copy()
        
        # 1. Add Gaussian noise to numerical features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            noise = np.random.normal(0, self.noise_std * X[col].std(), len(X))
            X_aug[col + '_noised'] = X[col] + noise
        
        # 2. Bootstrap sampling
        X_boot, y_boot = resample(X, y, n_samples=n_augmented, random_state=42)
        X_aug = pd.concat([X_aug, X_boot], ignore_index=True)
        y_aug = pd.concat([y_aug, y_boot], ignore_index=True)
        
        # 3. Feature combinations (mixup)
        n_mixup = min(n_augmented // 2, len(X))
        indices = np.random.choice(len(X), n_mixup * 2, replace=False)
        
        for i in range(0, n_mixup * 2, 2):
            lambda_val = np.random.beta(0.5, 0.5)
            mixed_features = lambda_val * X.iloc[indices[i]] + (1 - lambda_val) * X.iloc[indices[i+1]]
            mixed_target = lambda_val * y.iloc[indices[i]] + (1 - lambda_val) * y.iloc[indices[i+1]]
            
            X_aug = pd.concat([X_aug, pd.DataFrame([mixed_features])], ignore_index=True)
            y_aug = pd.concat([y_aug, pd.Series([mixed_target])], ignore_index=True)
        
        logger.info(f"Augmented data from {len(X)} to {len(X_aug)} samples")
        return X_aug, y_aug
    
    def create_synthetic_scenarios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create realistic synthetic scenarios"""
        
        synthetic_scenarios = []
        
        # Scenario 1: High mileage, low age (fleet cars)
        fleet_cars = df[df['Kms_Driven'] > df['Kms_Driven'].quantile(0.75)]
        fleet_cars['Kms_Driven'] = fleet_cars['Kms_Driven'] * 1.5
        synthetic_scenarios.append(fleet_cars)
        
        # Scenario 2: Low mileage, high age (garage queens)
        garage_queens = df[df['Kms_Driven'] < df['Kms_Driven'].quantile(0.25)]
        garage_queens['Kms_Driven'] = garage_queens['Kms_Driven'] * 0.5
        synthetic_scenarios.append(garage_queens)
        
        # Scenario 3: Multiple owners
        multi_owner = df[df['Owner'] == 0].copy()
        multi_owner['Owner'] = 3
        multi_owner['Selling_Price'] = multi_owner['Selling_Price'] * 0.85
        synthetic_scenarios.append(multi_owner)
        
        augmented_df = pd.concat(synthetic_scenarios, ignore_index=True)
        logger.info(f"Created {len(augmented_df)} synthetic scenarios")
        
        return augmented_df