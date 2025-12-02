# src/retraining/retrain.py

from pathlib import Path
from datetime import datetime

from src.models.train import (
    train_customer_segments,
    train_card_risk_model,
    train_fraud_model,
)
from src.utils.io_utils import load_master_dataset  # if you have it; else read parquet directly

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT / "data" / "processed"


def main():
    # 1. Load latest data
    master_path = PROCESSED_PATH / "master_dataset.parquet"
    print(f"[retrain] loading data from {master_path}")
    # or your own loader:
    # df = load_master_dataset()
    import pandas as pd
    df = pd.read_parquet(master_path)

    # 2. Call same training functions (they save v2 models)
    train_customer_segments(df)
    train_card_risk_model(df)
    train_fraud_model(df)

    print("[retrain] completed full pipeline")


if __name__ == "__main__":
    main()
