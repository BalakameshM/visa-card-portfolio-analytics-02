# scripts/test_predict.py

import sys
from pathlib import Path

# ------------------------------------------------------------------
# Make sure Python can find the "src" package
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]  # points to project root: D:/visa_card_portfolio_analytics
sys.path.append(str(ROOT))

from src.models.predict import (
    predict_customer_segment,
    predict_card_risk,
    predict_fraud,
)


def test_customer_segment():
    """
    Test customer segmentation prediction.
    Features MUST match the columns used in train_customer_segments().
    """
    customer_features = {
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

    print("\n--- CUSTOMER SEGMENT PREDICTION ---")
    segment = predict_customer_segment(customer_features)
    print("Input:", customer_features)
    print("Predicted segment:", segment)


def test_card_risk():
    """
    Test card risk prediction.
    Features MUST match the card_feature_cols in train_card_risk_model():
      - card_avg_spend
      - card_total_spend
      - card_max_spend
      - card_unique_mcc
      - card_txn_count
    """
    card_features = {
        "card_avg_spend": 45.2,
        "card_total_spend": 25000.0,
        "card_max_spend": 1800.0,
        "card_unique_mcc": 20,
        "card_txn_count": 1500,
    }

    print("\n--- CARD RISK PREDICTION ---")
    risk = predict_card_risk(card_features)
    print("Input:", card_features)
    print("Output:", risk)


def test_fraud():
    """
    Test fraud / anomaly prediction.
    Features MUST match fraud_feature_cols in train_fraud_model():
      - amount
      - txn_year
      - txn_month
      - txn_dayofweek
      - txn_is_weekend
    """
    fraud_features = {
        "amount": 120.5,
        "txn_year": 2024,
        "txn_month": 11,
        "txn_dayofweek": 5,   # 0 = Monday, 6 = Sunday
        "txn_is_weekend": 1,  # 1 if Sat/Sun else 0
    }

    print("\n--- FRAUD PREDICTION ---")
    result = predict_fraud(fraud_features)
    print("Input:", fraud_features)
    print("Output:", result)


def main():
    print("Project root:", ROOT)
    test_customer_segment()
    test_card_risk()
    test_fraud()


if __name__ == "__main__":
    main()
