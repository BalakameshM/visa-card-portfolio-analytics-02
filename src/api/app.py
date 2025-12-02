# src/api/app.py

from fastapi import FastAPI
from pathlib import Path
import sys

# make sure src package is importable when running via `uvicorn src.api.app:app`
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.api.schemas import (
    CustomerFeatures,
    CustomerSegmentResponse,
    CardRiskFeatures,
    CardRiskResponse,
    FraudFeatures,
    FraudResponse,
)
from src.models.predict import (
    predict_customer_segment,
    predict_card_risk,
    predict_fraud,
)

app = FastAPI(
    title="Visa Card Portfolio Analytics API",
    version="0.1.0",
)


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "API is running"}


# ---------- Customer segmentation ----------

@app.post("/predict/customer-segment", response_model=CustomerSegmentResponse)
def api_customer_segment(payload: CustomerFeatures):
    segment = predict_customer_segment(payload.dict())
    return CustomerSegmentResponse(segment=segment)


# ---------- Card risk ----------

@app.post("/predict/card-risk", response_model=CardRiskResponse)
def api_card_risk(payload: CardRiskFeatures):
    out = predict_card_risk(payload.dict())
    return CardRiskResponse(risk_score=out["risk_score"])


# ---------- Fraud / anomaly ----------

@app.post("/predict/fraud", response_model=FraudResponse)
def api_fraud(payload: FraudFeatures):
    out = predict_fraud(payload.dict())
    return FraudResponse(
        anomaly_score=out["anomaly_score"],
        fraud_flag=out["fraud_flag"],
    )
