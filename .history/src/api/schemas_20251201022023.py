# src/api/schemas.py
from pydantic import BaseModel


# ---------- Customer segmentation ----------

class CustomerFeatures(BaseModel):
    cust_avg_spend: float
    cust_max_spend: float
    cust_min_spend: float
    cust_total_spend: float
    cust_avg_credit_limit: float
    cust_num_credit_cards: float
    cust_total_debt: float
    cust_yearly_income: float
    cust_unique_mcc: float
    cust_txn_count: float


class CustomerSegmentResponse(BaseModel):
    segment: int


# ---------- Card risk ----------

class CardRiskFeatures(BaseModel):
    card_avg_spend: float
    card_total_spend: float
    card_max_spend: float
    card_unique_mcc: float
    card_txn_count: float


class CardRiskResponse(BaseModel):
    risk_score: float


# ---------- Fraud / anomaly ----------

class FraudFeatures(BaseModel):
    amount: float
    txn_year: int
    txn_month: int
    txn_dayofweek: int
    txn_is_weekend: int


class FraudResponse(BaseModel):
    anomaly_score: float
    fraud_flag: int
