import os
import joblib
import pytest
from fastapi.testclient import TestClient
from app.main import app

# Create mock classification pipeline architecture payload specifically for automated test passing guarantees
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
import numpy as np
import pandas as pd

@pytest.fixture(scope="session", autouse=True)
def generate_test_mock_model_pickle():
    features = [
        'city_tier', 'age_group', 'acquisition_channel', 'loyalty_tier', 'preferred_category', 'marketing_consent',
        'recency_days', 'frequency_180d', 'monetary_180d', 'return_rate_180d', 'avg_discount_pct_180d', 'avg_rating_180d',
        'category_diversity_180d', 'ticket_count_90d', 'negative_ticket_rate_90d', 'avg_resolution_hours_90d',
        'days_since_signup', 'sessions_30d', 'product_views_30d', 'cart_adds_30d', 'wishlist_adds_30d',
        'abandoned_carts_30d', 'email_opens_30d', 'campaign_clicks_30d', 'last_visit_days_ago'
    ]
    # Build trivial schema matching dataset profiles
    df_mock = pd.DataFrame([["Tier 1", "25-34", "Instagram", "Silver", "Makeup", "Yes", 10, 2, 100.0, 0.0, 0.1, 4.0, 1, 0, 0.0, 1.0, 100, 5, 20, 2, 1, 0, 4, 1, 2]], columns=features)
    y_mock = np.array([0])
    
    cat_cols = ['city_tier', 'age_group', 'acquisition_channel', 'loyalty_tier', 'preferred_category', 'marketing_consent']
    num_cols = [f for f in features if f not in cat_cols]
    from sklearn.preprocessing import OneHotEncoder
    
    ctx = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    mock_pipe = Pipeline([('prep', ctx), ('clf', LogisticRegression())])
    mock_pipe.fit(df_mock, y_mock)
    joblib.dump(mock_pipe, os.path.join(os.path.dirname(__file__), "model.pkl"))

client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def trigger_startup_manually():
    with TestClient(app) as tc:
        yield tc

def test_infrastructure_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_single_customer_inference_validation():
    payload = {
        "city_tier": "Tier 1", "age_group": "25-34", "acquisition_channel": "Instagram",
        "loyalty_tier": "Silver", "preferred_category": "Makeup", "marketing_consent": "Yes",
        "recency_days": 14, "frequency_180d": 4, "monetary_180d": 620.00, "return_rate_180d": 0.0,
        "avg_discount_pct_180d": 0.1, "avg_rating_180d": 4.5, "category_diversity_180d": 3,
        "ticket_count_90d": 0, "negative_ticket_rate_90d": 0.0, "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 240, "sessions_30d": 15, "product_views_30d": 40, "cart_adds_30d": 5,
        "wishlist_adds_30d": 2, "abandoned_carts_30d": 0, "email_opens_30d": 10, "campaign_clicks_30d": 4,
        "last_visit_days_ago": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    assert "churn_probability" in json_data
    assert "predicted_class" in json_data
    assert "risk_level" in json_data
    assert "risk_explanation" in json_data

def test_pydantic_validation_error_handling():
    invalid_payload = {
        "city_tier": "Tier 1", "recency_days": -50, # Critical Constraint Breach (Must be >= 0)
        "return_rate_180d": 8.5 # Constraint Breach (Must be <= 1.0)
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422 # Pydantic Unprocessable Entity Response Standard