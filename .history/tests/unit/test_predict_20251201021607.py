# tests/unit/test_predict.py

from src.models.predict import (
    predict_customer_segment,
    predict_card_risk,
    predict_fraud,
)


def test_predict_customer_segment_runs():
    features = {
        "cust_avg_spend": 50.0,
        "cust_max_spend": 1200.0,
        "cust_min_spend": -300.0,
        "cust_total_spend": 80000.0,
        "cust_avg_credit_limit": 15000.0,
        "cust_num_credit_cards": 3,
        "cust_total_debt": 60000.0,
        "cust_yearly_income": 45000.0,
        "cust_unique_mcc": 50,
        "cust_txn_count": 10000,
    }
    label = predict_customer_segment(features)
    assert isinstance(label, int)


def test_predict_card_risk_runs():
    features = {
        "card_avg_spend": 45.2,
        "card_total_spend": 25000.0,
        "card_max_spend": 1800.0,
        "card_unique_mcc": 20,
        "card_txn_count": 1500,
    }
    out = predict_card_risk(features)
    assert "risk_score" in out


def test_predict_fraud_runs():
    features = {
        "amount": 120.5,
        "txn_year": 2024,
        "txn_month": 11,
        "txn_dayofweek": 5,
        "txn_is_weekend": 1,
    }
    out = predict_fraud(features)
    assert "anomaly_score" in out
