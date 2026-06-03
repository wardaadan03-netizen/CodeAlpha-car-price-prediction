# scripts/run_pipeline.py (Fixed - No emojis for Windows)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import logging
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

from src.data.collector import CarDataCollector
from src.data.preprocessor import DataPreprocessor
from src.data.augmenter import DataAugmenter
from src.data.validation import DataValidator
from src.features.engineer import UltimateFeatureEngineer
from src.features.selector import FeatureSelector
from src.models.ensemble import UltimateCarPriceModel
from src.evaluation.validator import ModelValidator
from src.evaluation.explainer import ModelExplainer

# Fix for Windows console encoding
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Setup logging - remove emojis for Windows compatibility
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/pipeline.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def run_complete_pipeline():
    """Execute end-to-end ML pipeline"""
    
    logger.info("="*60)
    logger.info("STARTING COMPLETE ML PIPELINE")
    logger.info("="*60)
    
    # Step 1: Data Collection
    logger.info("\nSTEP 1: Data Collection")
    collector = CarDataCollector()
    
    # Load your Kaggle data
    df_raw = collector.collect_kaggle_data("data/raw/car_data.csv")
    logger.info(f"Loaded {len(df_raw)} records")
    
    # Add synthetic data
    df_synthetic = collector.create_synthetic_data(5000)
    df = pd.concat([df_raw, df_synthetic], ignore_index=True)
    logger.info(f"Total records after augmentation: {len(df)}")
    
    # Step 2: Data Validation
    logger.info("\nSTEP 2: Data Validation")
    validator = DataValidator()
    is_valid, errors = validator.validate_schema(df)
    if not is_valid:
        logger.warning(f"Schema validation errors: {errors}")
    
    quality_report = validator.get_data_quality_report(df)
    logger.info(f"Data quality: {quality_report['total_rows']} rows, {quality_report['duplicates']} duplicates")
    
    # Step 3: Preprocessing
    logger.info("\nSTEP 3: Data Preprocessing")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df)
    logger.info(f"After cleaning: {len(df_clean)} records")
    
    # Step 4: Feature Engineering
    logger.info("\nSTEP 4: Feature Engineering")
    engineer = UltimateFeatureEngineer()
    df_features = engineer.create_all_features(df_clean)
    logger.info(f"Generated {df_features.shape[1]} features")
    
    # Step 5: Feature Selection
    logger.info("\nSTEP 5: Feature Selection")
    target = 'Selling_Price'
    X = df_features.drop(columns=[target])
    y = df_features[target]
    
    # Select only numeric columns
    X_numeric = X.select_dtypes(include=[np.number])
    
    selector = FeatureSelector(n_features=min(50, X_numeric.shape[1]))
    selected_features = selector.select_features(X_numeric, y)
    X_selected = X_numeric[selected_features]
    logger.info(f"Selected {len(selected_features)} features")
    
    # Save feature selection report
    importance_report = selector.get_feature_importance_report()
    if len(importance_report) > 0:
        importance_report.to_csv("reports/feature_importance.csv", index=False)
    
    # Step 6: Model Training
    logger.info("\nSTEP 6: Model Training")
    model = UltimateCarPriceModel(use_gpu=False, n_folds=5)
    model.fit(X_selected, y)
    logger.info("Model training completed")
    
    # Step 7: Model Evaluation
    logger.info("\nSTEP 7: Model Evaluation")
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    # Retrain on training set
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    validator_metrics = ModelValidator(y_test, y_pred)
    metrics = validator_metrics.calculate_all_metrics()
    
    logger.info("\nPerformance Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")
    
    # STEP 8: Model Explainability
    logger.info("\nSTEP 8: Model Explainability")
    try:
        explainer = ModelExplainer(model, X_train.values, X_train.columns.tolist())
        explainer.plot_shap_summary(X_test.values[:100], save_path="reports/figures/shap_summary.png")
        logger.info("SHAP analysis saved to reports/figures/")
    except Exception as e:
        logger.warning(f"SHAP explainability skipped: {e}")
    
    # Step 9: Save Artifacts
    logger.info("\nSTEP 9: Saving Artifacts")
    # pyrefly: ignore [missing-import]
    import joblib
    
    model.save_model("models/ensemble_model.pkl")
    joblib.dump(engineer, "models/feature_engineer.pkl")
    joblib.dump(preprocessor, "models/preprocessor.pkl")
    joblib.dump(selector, "models/feature_selector.pkl")
    joblib.dump(selected_features, "models/selected_features.pkl")
    logger.info("Models saved to models/ directory")
    
    # Save metrics
    with open("reports/metrics.json", "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                   for k, v in metrics.items()}, f, indent=2)
    
    # Generate HTML report
    try:
        html_report = validator_metrics.generate_report()
        with open("reports/model_performance.html", "w", encoding='utf-8') as f:
            f.write(html_report)
        logger.info("HTML report saved to reports/model_performance.html")
    except Exception as e:
        logger.warning(f"HTML report generation failed: {e}")
    
    # Step 10: Validation Plots
    logger.info("\nSTEP 10: Generating Visualizations")
    try:
        validator_metrics.plot_diagnostics(save_path="reports/figures/diagnostics.png")
        logger.info("Diagnostic plots saved to reports/figures/")
    except Exception as e:
        logger.warning(f"Plot generation failed: {e}")
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info(f"Models saved to: models/")
    logger.info(f"Reports saved to: reports/")
    logger.info(f"Best R2 Score: {metrics.get('R2', 0):.4f}")
    logger.info("="*60)
    
    return model, engineer, metrics

if __name__ == "__main__":
    model, engineer, metrics = run_complete_pipeline()