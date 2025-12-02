# src/features/build_features.py

# --------------------------------------------------
# FIX PATHS FOR ABSOLUTE IMPORTS (REQUIRED)
# --------------------------------------------------
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

# --------------------------------------------------
# Imports
# --------------------------------------------------
from typing import Tuple
import numpy as np
import pandas as pd

from src.data.load_data import load_all


# --------------------------------------------------
# Paths
# --------------------------------------------------
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load Master Dataset
# --------------------------------------------------
def _load_master() -> pd.DataFrame:
    path = PROCESSED_DIR / "master_dataset.parquet"
    df = pd.read_parquet(path)
    return df


# --------------------------------------------------
# Time Features
# --------------------------------------------------
def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    date_cols = ["date", "expires", "acct_open_date"]

    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format='mixed', errors="coerce")

    fe_df = df.copy()

    fe_df["txn_date"] = fe_df["date"].dt.date
    fe_df["txn_year"] = fe_df["date"].dt.year
    fe_df["txn_month"] = fe_df["date"].dt.month
    fe_df["txn_day"] = fe_df["date"].dt.day
    fe_df["txn_dayofweek"] = fe_df["date"].dt.dayofweek
    fe_df["txn_is_weekend"] = fe_df["txn_dayofweek"].isin([5, 6]).astype(int)
    fe_df["txn_hour"] = 12  # dataset is day-level

    return fe_df


# --------------------------------------------------
# Clean Money Columns
# --------------------------------------------------
def _clean_money_columns(fe_df: pd.DataFrame) -> pd.DataFrame:
    money_cols = ["amount", "credit_limit", "total_debt", "yearly_income"]

    for col in money_cols:
        if col not in fe_df.columns:
            continue

        raw_col = f"{col}_raw"
        fe_df[raw_col] = fe_df[col].astype(str)
        num_str = fe_df[raw_col].str.extract(r"([-+]?\d*\.?\d+)", expand=False)
        fe_df[col] = pd.to_numeric(num_str, errors="coerce")

    return fe_df


# --------------------------------------------------
# Customer Features
# --------------------------------------------------
def _build_customer_features(fe_df: pd.DataFrame) -> pd.DataFrame:
    customer_agg = fe_df.groupby("client_id").agg(
        amount_mean=("amount", "mean"),
        amount_max=("amount", "max"),
        amount_min=("amount", "min"),
        amount_sum=("amount", "sum"),
        credit_limit_mean=("credit_limit", "mean"),
        num_cards_mean=("num_credit_cards", "mean"),
        total_debt_mean=("total_debt", "mean"),
        yearly_income_mean=("yearly_income", "mean"),
        unique_mcc=("mcc", "nunique"),
        txn_count=("transaction_id", "count"),
    )

    customer_agg.columns = [
        "cust_avg_spend",
        "cust_max_spend",
        "cust_min_spend",
        "cust_total_spend",
        "cust_avg_credit_limit",
        "cust_num_credit_cards",
        "cust_total_debt",
        "cust_yearly_income",
        "cust_unique_mcc",
        "cust_txn_count",
    ]

    return customer_agg.reset_index()


# --------------------------------------------------
# Card Features
# --------------------------------------------------
def _build_card_features(fe_df: pd.DataFrame) -> pd.DataFrame:
    card_agg = fe_df.groupby("card_id").agg(
        amount_mean=("amount", "mean"),
        amount_sum=("amount", "sum"),
        amount_max=("amount", "max"),
        unique_mcc=("mcc", "nunique"),
        txn_count=("transaction_id", "count"),
    )

    card_agg.columns = [
        "card_avg_spend",
        "card_total_spend",
        "card_max_spend",
        "card_unique_mcc",
        "card_txn_count",
    ]

    return card_agg.reset_index()


# --------------------------------------------------
# Merchant Features
# --------------------------------------------------
def _build_merchant_features(fe_df: pd.DataFrame) -> pd.DataFrame:
    merchant_agg = fe_df.groupby("merchant_id").agg(
        amount_mean=("amount", "mean"),
        amount_sum=("amount", "sum"),
        amount_max=("amount", "max"),
        txn_count=("transaction_id", "count"),
        unique_customers=("client_id", "nunique"),
    )

    merchant_agg.columns = [
        "m_avg_spend",
        "m_total_spend",
        "m_max_spend",
        "m_txn_count",
        "m_unique_customers",
    ]

    return merchant_agg.reset_index()


# --------------------------------------------------
# Transaction Sample (Downsample)
# --------------------------------------------------
def _build_transaction_sample(fe_df: pd.DataFrame, n_sample: int = 500_000) -> pd.DataFrame:
    txn_cols = [
        "transaction_id",
        "client_id",
        "card_id",
        "merchant_id",
        "date",
        "txn_year",
        "txn_month",
        "txn_dayofweek",
        "txn_is_weekend",
        "amount",
        "mcc",
        "mcc_category",
        "use_chip",
        "merchant_city",
        "merchant_state",
        "zip",
    ]

    fe_df = fe_df[[c for c in txn_cols if c in fe_df.columns]].copy()

    n_sample = min(n_sample, len(fe_df))
    return fe_df.sample(n=n_sample, random_state=42)


# --------------------------------------------------
# Main Orchestration Function
# --------------------------------------------------
def build_all_features(n_txn_sample: int = 500_000) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    master_df = _load_master()
    fe_df = _add_time_features(master_df)
    fe_df = _clean_money_columns(fe_df)

    customer_features = _build_customer_features(fe_df)
    card_features = _build_card_features(fe_df)
    merchant_features = _build_merchant_features(fe_df)
    txn_sample = _build_transaction_sample(fe_df, n_sample=n_txn_sample)

    customer_features.to_parquet(PROCESSED_DIR / "customer_features_01.parquet", index=False)
    card_features.to_parquet(PROCESSED_DIR / "card_features_02.parquet", index=False)
    merchant_features.to_parquet(PROCESSED_DIR / "merchant_features_03.parquet", index=False)
    txn_sample.to_parquet(PROCESSED_DIR / "transaction_features_sample_04.parquet", index=False)

    print("Saved customer_features_01.parquet", customer_features.shape)
    print("Saved card_features_02.parquet    ", card_features.shape)
    print("Saved merchant_features_03.parquet", merchant_features.shape)
    print("Saved transaction_features_sample_04.parquet", txn_sample.shape)

    return customer_features, card_features, merchant_features


# --------------------------------------------------
# Script Entry Point
# --------------------------------------------------
if __name__ == "__main__":
    build_all_features()
