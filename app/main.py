from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model  = joblib.load(os.path.join(BASE_DIR, "../model/churn_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "../model/scaler.pkl"))

app = FastAPI(title="Churn Predictor API", version="1.0")

class CustomerData(BaseModel):
    tenure: float
    monthly_charges: float
    total_charges: float
    num_products: float
    support_calls: float
    satisfaction_score: float

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Churn Predictor API is running"}

@app.post("/predict")
def predict(data: CustomerData):
    try:
        features = np.array([[
            data.tenure,
            data.monthly_charges,
            data.total_charges,
            data.num_products,
            data.support_calls,
            data.satisfaction_score
        ]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        return {
            "churn_prediction": int(prediction),
            "churn_label": "Yes" if prediction == 1 else "No",
            "churn_probability": round(float(probability), 4)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
