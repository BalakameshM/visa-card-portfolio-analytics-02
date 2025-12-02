# tests/e2e/test_mini_training_pipeline.py

from pathlib import Path

import numpy as np

from src.utils import io_utils
from src.models.predict import (
    predict_customer_segment,
    predict_card_risk,
    predict_fraud,
)

# Project paths
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT / "data" / "processed"


def test_end_to_end_small_pipeline():
    """
    Mini end-to-end test:

    - Load a real customer feature row and predict its segment.
    - Load a real card feature row and predict its risk score.
    - Load a real transaction row and predict fraud/anomaly.

    This proves that:
    - our saved parquet features are readable,
    - our saved models can be loaded,
    - the predict_* functions run end-to-end on real data.
    """

    # -------- 1) Customer segment prediction on real data --------
    cust_df = io_utils.load_parquet(PROCESSED_PATH / "customer_features.parquet")
    assert len(cust_df) > 0, "customer_features.parquet is empty"

    cust_row = cust_df.iloc[0]
    customer_features = {
        "cust_avg_spend": float(cust_row["cust_avg_spend"]),
        "cust_max_spend": float(cust_row["cust_max_spend"]),
        "cust_min_spend": float(cust_row["cust_min_spend"]),
        "cust_total_spend": float(cust_row["cust_total_spend"]),
        "cust_avg_credit_limit": float(cust_row["cust_avg_credit_limit"]),
        "cust_num_credit_cards": float(cust_row["cust_num_credit_cards"]),
        "cust_total_debt": float(cust_row["cust_total_debt"]),
        "cust_yearly_income": float(cust_row["cust_yearly_income"]),
        "cust_unique_mcc": float(cust_row["cust_unique_mcc"]),
        "cust_txn_count": float(cust_row["cust_txn_count"]),
    }

    seg = predict_customer_segment(customer_features)
    assert isinstance(seg, int)

    # -------- 2) Card risk prediction on real data --------
    card_df = io_utils.load_parquet(PROCESSED_PATH / "card_risk_features.parquet")
    assert len(card_df) > 0, "card_risk_features.parquet is empty"

    card_row = card_df.iloc[0]
    card_features = {
        "card_avg_spend": float(card_row["card_avg_spend"]),
        "card_total_spend": float(card_row["card_total_spend"]),
        "card_max_spend": float(card_row["card_max_spend"]),
        "card_unique_mcc": float(card_row["card_unique_mcc"]),
        "card_txn_count": float(card_row["card_txn_count"]),
    }

    risk = predict_card_risk(card_features)
    assert "risk_score" in risk
    assert isinstance(risk["risk_score"], float)

    # -------- 3) Fraud prediction on real transaction data --------
    txn_df = io_utils.load_parquet(PROCESSED_PATH / "transaction_fraud_scores.parquet")
    assert len(txn_df) > 0, "transaction_fraud_scores.parquet is empty"

    t = txn_df.iloc[0]
    fraud_features = {
        "amount": float(t["amount"]),
        "txn_year": int(t["txn_year"]),
        "txn_month": int(t["txn_month"]),
        "txn_dayofweek": int(t["txn_dayofweek"]),
        "txn_is_weekend": int(t["txn_is_weekend"]),
    }

    fraud = predict_fraud(fraud_features)
    assert "anomaly_score" in fraud and "fraud_flag" in fraud
    assert isinstance(fraud["anomaly_score"], float)
    assert fraud["fraud_flag"] in (0, 1)
