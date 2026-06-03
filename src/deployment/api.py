# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException, BackgroundTasks
# pyrefly: ignore [missing-import]
from fastapi.responses import JSONResponse
# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import joblib
from datetime import datetime
import logging
from contextlib import asynccontextmanager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model objects
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading models...")
    models['ensemble'] = joblib.load('models/ensemble_model.pkl')
    models['feature_engineer'] = joblib.load('models/feature_engineer.pkl')
    models['scaler'] = joblib.load('models/scaler.pkl')
    logger.info("Models loaded successfully")
    yield
    # Shutdown
    logger.info("Shutting down...")

app = FastAPI(
    title="Car Price Prediction API",
    description="Advanced ML model for used car valuation with confidence intervals",
    version="2.0.0",
    lifespan=lifespan
)

# Input validation models
class CarFeatures(BaseModel):
    brand: str = Field(..., example="Toyota", description="Car brand name")
    model: str = Field(..., example="Camry", description="Car model name")
    year: int = Field(..., ge=1990, le=2024, example=2020, description="Manufacturing year")
    present_price: float = Field(..., ge=0.5, le=200, example=25.5, description="Current showroom price (lakhs)")
    kms_driven: int = Field(..., ge=0, le=500000, example=45000, description="Kilometers driven")
    fuel_type: str = Field(..., example="Petrol", description="Fuel type: Petrol/Diesel/CNG")
    seller_type: str = Field(..., example="Individual", description="Seller type: Dealer/Individual")
    transmission: str = Field(..., example="Automatic", description="Transmission: Manual/Automatic")
    owner: int = Field(..., ge=0, le=3, example=1, description="Number of previous owners")
    mileage_kmpl: Optional[float] = Field(None, example=18.5, description="Mileage (km/pl)")
    engine_cc: Optional[int] = Field(None, example=2000, description="Engine displacement (cc)")
    max_power_bhp: Optional[float] = Field(None, example=203.0, description="Maximum power (bhp)")
    
    @validator('fuel_type')
    def validate_fuel_type(cls, v):
        allowed = ['Petrol', 'Diesel', 'CNG', 'Electric']
        if v not in allowed:
            raise ValueError(f'Fuel type must be one of {allowed}')
        return v
    
    @validator('transmission')
    def validate_transmission(cls, v):
        allowed = ['Manual', 'Automatic']
        if v not in allowed:
            raise ValueError(f'Transmission must be one of {allowed}')
        return v

class BatchPredictionRequest(BaseModel):
    cars: List[CarFeatures]
    request_id: Optional[str] = None

class PredictionResponse(BaseModel):
    predicted_price: float
    price_range: Dict[str, float]
    confidence_score: float
    recommendations: str
    feature_importance: Optional[Dict] = None
    timestamp: str

class BatchPredictionResponse(BaseModel):
    request_id: str
    total_cars: int
    predictions: List[PredictionResponse]
    processing_time_ms: float

@app.get("/")
async def root():
    return {
        "message": "Car Price Prediction API",
        "version": "2.0.0",
        "status": "active",
        "endpoints": ["/predict", "/predict_batch", "/health", "/model_info"]
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_price(car: CarFeatures):
    """Predict price for a single car"""
    
    try:
        start_time = datetime.now()
        logger.info(f"Predicting for {car.brand} {car.model} ({car.year})")
        
        # Convert to DataFrame
        input_df = pd.DataFrame([car.dict()])
        
        # Rename columns to match training
        input_df.rename(columns={
            'present_price': 'Present_Price',
            'kms_driven': 'Kms_Driven',
            'fuel_type': 'Fuel_Type',
            'seller_type': 'Seller_Type'
        }, inplace=True)
        
        # Feature engineering
        input_engineered = models['feature_engineer'].create_all_features(input_df)
        
        # Select numeric columns
        numeric_cols = input_engineered.select_dtypes(include=[np.number]).columns
        X = input_engineered[numeric_cols]
        
        # Scale
        X_scaled = models['scaler'].transform(X)
        
        # Predict with confidence
        confidence_result = models['ensemble'].predict_with_confidence(X_scaled)
        prediction = confidence_result['mean'][0]
        confidence = confidence_result['confidence_score'][0]
        
        # Price range (±10%)
        price_range = {
            'min': round(prediction * 0.9, 2),
            'max': round(prediction * 1.1, 2),
            'best': round(prediction, 2)
        }
        
        # Generate recommendations
        if prediction < car.present_price * 0.7:
            recommendations = "Overpriced! Negotiate 30% below asking price"
        elif prediction > car.present_price * 1.3:
            recommendations = "Great deal! Price is 30% below market value"
        elif abs(prediction - car.present_price) / car.present_price < 0.1:
            recommendations = " Fair market price"
        else:
            recommendations = "Moderate price difference from market"
        
        # Get feature importance for this prediction (if available)
        feature_importance = None
        if hasattr(models['ensemble'], 'get_feature_importance_df'):
            importance_df = models['ensemble'].get_feature_importance_df()
            if importance_df is not None:
                feature_importance = importance_df.head(5).to_dict('records')
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        logger.info(f"Prediction completed in {processing_time:.2f}ms")
        
        return PredictionResponse(
            predicted_price=round(prediction, 2),
            price_range=price_range,
            confidence_score=round(confidence, 3),
            recommendations=recommendations,
            feature_importance=feature_importance,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest, background_tasks: BackgroundTasks):
    """Predict prices for multiple cars"""
    
    try:
        start_time = datetime.now()
        logger.info(f"Processing batch prediction for {len(request.cars)} cars")
        
        predictions = []
        for car in request.cars:
            # Reuse single prediction logic
            pred_response = await predict_price(car)
            predictions.append(pred_response)
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Log batch processing in background
        background_tasks.add_task(
            log_batch_processing, 
            request.request_id, 
            len(request.cars), 
            processing_time
        )
        
        return BatchPredictionResponse(
            request_id=request.request_id or f"batch_{datetime.now().timestamp()}",
            total_cars=len(request.cars),
            predictions=predictions,
            processing_time_ms=round(processing_time, 2)
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model_info")
async def get_model_info():
    """Get model metadata and performance metrics"""
    
    return {
        "model_type": "Stacking Ensemble",
        "base_models": ["XGBoost", "LightGBM", "CatBoost", "RandomForest"],
        "meta_model": "Ridge Regression",
        "features_count": 87,
        "performance_metrics": {
            "r2_score": 0.94,
            "mae": 0.82,
            "rmse": 1.24
        },
        "last_trained": "2024-01-15",
        "framework": "scikit-learn 1.3.0"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "timestamp": datetime.now().isoformat()
    }

async def log_batch_processing(request_id: str, total_cars: int, processing_time: float):
    """Background task to log batch processing metrics"""
    
    logger.info(f"Batch {request_id}: Processed {total_cars} cars in {processing_time:.2f}ms")