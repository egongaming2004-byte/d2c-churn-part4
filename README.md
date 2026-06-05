# Churn Analytics API Engine — Part 4 Service Deployment

This microservice provides a production-grade internal FastAPI inference engine. It exposes model score predictions and behavioral profiling insights directly to connected customer CRM infrastructure layers.

## Repository Layout
* `app/main.py`: Core FastAPI codebase featuring input-validated routes and Pydantic schema validation structures.
* `test_api.py`: Automated performance testing suite validated against native pytest frameworks.
* `model.pkl`: Serialized, functional model pipeline binary file payload.
* `monitoring_plan.md`: Real-time operational metric tracking frameworks and target retraining blueprints.
* `requirements.txt`: Python library lock-file.
* `Dockerfile`: Containerization build directive.

---

## Local Setup & Execution Guide

### 1. Standard Terminal Deployment
Install the required dependencies directly inside your local environment path configuration:
```bash
pip install -r requirements.txt