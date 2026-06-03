# pyrefly: ignore [missing-import]
import pytest
# pyrefly: ignore [missing-import]
from fastapi.testclient import TestClient
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.deployment.api import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_predict():
    test_data = {
        "brand": "Toyota", "model": "Camry", "year": 2020,
        "present_price": 25.5, "kms_driven": 45000,
        "fuel_type": "Petrol", "seller_type": "Individual",
        "transmission": "Automatic", "owner": 1
    }
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    assert "predicted_price" in response.json()