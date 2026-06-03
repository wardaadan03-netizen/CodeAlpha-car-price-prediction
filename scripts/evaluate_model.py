import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import joblib
import argparse

from src.evaluation.validator import ModelValidator
from sklearn.model_selection import train_test_split

def evaluate_model(model_path, data_path):
    # Load
    model = joblib.load(model_path)
    engineer = joblib.load("models/feature_engineer.pkl")
    
    # Prepare data
    df = pd.read_csv(data_path)
    df = engineer.create_all_features(df)
    
    X = df.select_dtypes(include=[np.number]).drop('Selling_Price', axis=1)
    y = df['Selling_Price']
    
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Predict
    y_pred = model.predict(X_test.values)
    
    # Evaluate
    validator = ModelValidator(y_test.values, y_pred)
    metrics = validator.calculate_all_metrics()
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("="*50)
    
    # Generate plots
    validator.plot_diagnostics(save_path="reports/evaluation_plots.png")
    
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="models/ensemble_model.pkl")
    parser.add_argument("--data_path", default="data/raw/car_data.csv")
    args = parser.parse_args()
    
    evaluate_model(args.model_path, args.data_path)