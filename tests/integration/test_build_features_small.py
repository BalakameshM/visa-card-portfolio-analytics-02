# tests/integration/test_build_features_small.py

from pathlib import Path

import pandas as pd

from src.utils import io_utils


# Project root = .../visa_card_portfolio_analytics
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT / "data" / "processed"


def _assert_file_with_columns(path: Path, required_cols: list[str]):
    """Helper to check that a parquet file exists and has required columns."""
    assert path.exists(), f"Expected feature file not found: {path}"
    df = io_utils.load_parquet(path)
    assert len(df) > 0, f"{path.name} is empty"
    missing = set(required_cols) - set(df.columns)
    assert (
        not missing
    ), f"{path.name} is missing required columns: {missing}"
    return df


def test_customer_features_parquet():
    """Customer-level feature table should exist and have expected columns."""
    path = PROCESSED_PATH / "customer_features.parquet"
    required_cols = [
        "client_id",
        "cust_avg_spend",
        "cust_total_spend",
        "cust_avg_credit_limit",
        "cust_num_credit_cards",
        "cust_yearly_income",
        "cust_txn_count",
    ]
    _assert_file_with_columns(path, required_cols)


def test_card_features_parquet():
    """Card-level feature table should exist and have expected columns."""
    path = PROCESSED_PATH / "card_features.parquet"
    required_cols = [
        "card_id",
        "card_avg_spend",
        "card_total_spend",
        "card_max_spend",
        "card_unique_mcc",
        "card_txn_count",
    ]
    _assert_file_with_columns(path, required_cols)


def test_merchant_features_parquet():
    """Merchant-level feature table should exist and have expected columns."""
    path = PROCESSED_PATH / "merchant_features.parquet"
    required_cols = [
        "merchant_id",
        "m_avg_spend",
        "m_total_spend",
        "m_max_spend",
        "m_txn_count",
        "m_unique_customers",
    ]
    _assert_file_with_columns(path, required_cols)


def test_transaction_fraud_scores_parquet():
    """
    Transaction-level fraud scores table should exist and have expected columns.

    This is produced in 05_fraud_detection.ipynb and used later in the dashboard.
    """
    path = PROCESSED_PATH / "transaction_fraud_scores.parquet"
    required_cols = [
        "transaction_id",
        "card_id",
        "client_id",
        "amount",
        "mcc",
        "txn_year",
        "txn_month",
        "txn_dayofweek",
        "txn_is_weekend",
        "anomaly_score",
        "fraud_flag",
    ]
    _assert_file_with_columns(path, required_cols)
