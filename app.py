import os
import joblib
import pandas as pd
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="D2C Customer Churn Scoring API",
    description="Production-grade inference service delivering risk estimations and behavioral profiling inputs to downstream CRM systems.",
    version="1.0.0"
)

# Global model pipeline placeholder loading mechanism
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model_pipeline = None

@app.on_event("startup")
def load_model_artifact():
    global model_pipeline
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Critical System Failure: Model file not localized at layout path {MODEL_PATH}")
    model_pipeline = joblib.load(MODEL_PATH)

# ==============================================================================
# PYDANTIC RECONSTRUCTION SCHEMAS
# ==============================================================================
class CustomerFeatures(BaseModel):
    city_tier: str = Field(..., examples=["Tier 1"])
    age_group: str = Field(..., examples=["25-34"])
    acquisition_channel: str = Field(..., examples=["Instagram"])
    loyalty_tier: str = Field(..., examples=["Silver"])
    preferred_category: str = Field(..., examples=["Makeup"])
    marketing_consent: str = Field(..., examples=["Yes"])
    recency_days: int = Field(..., ge=0, examples=[45])
    frequency_180d: int = Field(..., ge=0, examples=[3])
    monetary_180d: float = Field(..., ge=0.0, examples=[540.50])
    return_rate_180d: float = Field(..., ge=0.0, le=1.0, examples=[0.0])
    avg_discount_pct_180d: float = Field(..., ge=0.0, le=1.0, examples=[0.15])
    avg_rating_180d: float = Field(..., ge=1.0, le=5.0, examples=[4.2])
    category_diversity_180d: int = Field(..., ge=1, examples=[2])
    ticket_count_90d: int = Field(..., ge=0, examples=[1])
    negative_ticket_rate_90d: float = Field(..., ge=0.0, le=1.0, examples=[0.0])
    avg_resolution_hours_90d: float = Field(..., ge=0.0, examples=[2.5])
    days_since_signup: int = Field(..., ge=0, examples=[365])
    sessions_30d: int = Field(..., ge=0, examples=[12])
    product_views_30d: int = Field(..., ge=0, examples=[45])
    cart_adds_30d: int = Field(..., ge=0, examples=[4])
    wishlist_adds_30d: int = Field(..., ge=0, examples=[2])
    abandoned_carts_30d: int = Field(..., ge=0, examples=[1])
    email_opens_30d: int = Field(..., ge=0, examples=[8])
    campaign_clicks_30d: int = Field(..., ge=0, examples=[3])
    last_visit_days_ago: int = Field(..., ge=0, examples=[4])

class SinglePredictionResponse(BaseModel):
    churn_probability: float
    predicted_class: int
    risk_level: str
    risk_explanation: str

class BatchPredictionResponse(BaseModel):
    predictions: List[SinglePredictionResponse]

# ==============================================================================
# INTERACTION CORE ENDPOINTS
# ==============================================================================
@app.get("/health", tags=["Infrastructure Checks"])
def health_check():
    return {"status": "ok"}

def generate_risk_explanation(prob: float, features: dict) -> str:
    reasons = []
    if features["recency_days"] > 90:
        reasons.append(f"prolonged purchase inactivity ({features['recency_days']} recency days)")
    if features["ticket_count_90d"] >= 3:
        reasons.append(f"elevated support friction logs ({features['ticket_count_90d']} service tickets)")
    if features["last_visit_days_ago"] > 20:
        reasons.append(f"digital engagement drop-off ({features['last_visit_days_ago']} days since last app visit)")
    
    if not reasons:
        if prob >= 0.2913:
            return "Elevated risk profile triggered due to localized marginal shifts in multi-dimensional behavioral parameters."
        return "Customer parameters remain highly consistent with standard active loyalty benchmarks."
    
    return f"Elevated churn probability patterns verified due to: {', and '.join(reasons)}."

@app.post("/predict", response_model=SinglePredictionResponse, tags=["Inference Services"])
def predict_single_customer(payload: CustomerFeatures):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Inference pipeline components are currently uninitialized or unmapped.")
    
    input_df = pd.DataFrame([payload.model_dump()])
    
    prob = float(model_pipeline.predict_proba(input_df)[0, 1])
    pred_class = 1 if prob >= 0.2913 else 0
    
    if prob >= 0.60:
        risk_level = "high"
    elif prob >= 0.2913:
        risk_level = "medium"
    else:
        risk_level = "low"
        
    explanation = generate_risk_explanation(prob, payload.model_dump())
    
    return {
        "churn_probability": prob,
        "predicted_class": pred_class,
        "risk_level": risk_level,
        "risk_explanation": explanation
    }

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Inference Services"])
def predict_batch_customers(payload: List[CustomerFeatures]):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Inference pipeline components are currently uninitialized or unmapped.")
    
    results = []
    for customer in payload:
        input_df = pd.DataFrame([customer.model_dump()])
        prob = float(model_pipeline.predict_proba(input_df)[0, 1])
        pred_class = 1 if prob >= 0.2913 else 0
        
        if prob >= 0.60:
            risk_level = "high"
        elif prob >= 0.2913:
            risk_level = "medium"
        else:
            risk_level = "low"
            
        explanation = generate_risk_explanation(prob, customer.model_dump())
        
        results.append({
            "churn_probability": prob,
            "predicted_class": pred_class,
            "risk_level": risk_level,
            "risk_explanation": explanation
        })
        
    return {"predictions": results}
