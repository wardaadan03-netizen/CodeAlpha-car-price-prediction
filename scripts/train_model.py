import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import joblib
import argparse
import logging
from datetime import datetime

# pyrefly: ignore [missing-import]
import mlflow
# pyrefly: ignore [missing-import]
import mlflow.sklearn

from src.data.preprocessor import DataPreprocessor
from src.features.engineer import UltimateFeatureEngineer
from src.models.ensemble import UltimateCarPriceModel
from src.models.tuner import HyperparameterTuner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model(data_path: str, save_artifacts: bool = True):
    """Main training pipeline"""

    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)

    # Preprocess
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df)

    # Feature engineering
    engineer = UltimateFeatureEngineer()
    df_features = engineer.create_all_features(df_clean)

    # Split features
    X = df_features.drop('Selling_Price', axis=1)
    y = df_features['Selling_Price']

    X_numeric = X.select_dtypes(include=[np.number])

    # Hyperparameter tuning
    tuner = HyperparameterTuner(model_type='xgboost', n_iter=20)
    best_params = tuner.tune(X_numeric.values, y.values)
    logger.info(f"Best parameters: {best_params}")

    # Train model
    logger.info("Training final ensemble model")
    model = UltimateCarPriceModel(use_gpu=True)
    model.fit(X_numeric, y)

    # Save artifacts
    if save_artifacts:
        logger.info("Saving artifacts...")
        Path("models").mkdir(exist_ok=True)

        model.save_model("models/ensemble_model.pkl")
        joblib.dump(engineer, "models/feature_engineer.pkl")
        joblib.dump(preprocessor, "models/preprocessor.pkl")

        with open("models/feature_columns.txt", "w") as f:
            f.write("\n".join(X_numeric.columns))

    # MLflow tracking
    with mlflow.start_run():
        mlflow.log_params(best_params)
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_artifact("models/feature_columns.txt")

    logger.info("Training completed successfully!")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/raw/car_data.csv")
    parser.add_argument("--save_artifacts", action="store_true")

    args = parser.parse_args()

    train_model(args.data_path, args.save_artifacts)