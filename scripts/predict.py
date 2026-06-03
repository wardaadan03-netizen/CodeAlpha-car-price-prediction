import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
# pyrefly: ignore [missing-import]
import joblib
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def predict_single(car_dict):
    model = joblib.load("models/ensemble_model.pkl")
    engineer = joblib.load("models/feature_engineer.pkl")
    
    df = pd.DataFrame([car_dict])
    df = engineer.create_all_features(df)
    
    X = df.select_dtypes(include=['float64', 'int64'])
    prediction = model.predict(X.values)[0]
    
    return prediction

def predict_batch(csv_path, output_path):
    model = joblib.load("models/ensemble_model.pkl")
    engineer = joblib.load("models/feature_engineer.pkl")
    
    df = pd.read_csv(csv_path)
    df = engineer.create_all_features(df)
    
    X = df.select_dtypes(include=['float64', 'int64'])
    predictions = model.predict(X.values)
    
    result_df = pd.DataFrame({'predicted_price': predictions})
    result_df.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Input CSV path")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()
    
    if args.input:
        predict_batch(args.input, args.output)