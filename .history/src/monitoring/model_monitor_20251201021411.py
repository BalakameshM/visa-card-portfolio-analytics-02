# src/monitoring/model_monitor.py

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.models.persistence import load_fraud_model

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT / "data" / "processed"
REPORTS_PATH = ROOT / "src" / "monitoring" / "reports"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)


def run_model_monitor(batch_path: Path) -> Dict[str, float]:
    """
    Load a batch of transactions, run fraud model, compute monitoring metrics.
    Expects columns used in training fraud model.
    """
    iso, scaler = load_fraud_model()
    df = pd.read_parquet(batch_path)

    feature_cols = [
        "amount",
        "txn_year",
        "txn_month",
        "txn_dayofweek",
        "txn_is_weekend",
    ]
    X = df[feature_cols].copy()
    X_scaled = scaler.transform(X)

    scores = -iso.decision_function(X_scaled)
    df["anomaly_score_monitor"] = scores

    # if fraud_flag exists, compute basic metrics
    metrics = {
        "n_rows": len(df),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
    }

    if "fraud_flag" in df.columns:
        fraud_rate = float(df["fraud_flag"].mean())
        metrics["fraud_rate"] = fraud_rate

    # save for dashboard / inspection
    out_scores = REPORTS_PATH / f"fraud_scores_{batch_path.stem}.parquet"
    df.to_parquet(out_scores, index=False)
    print(f"[model_monitor] saved scored batch -> {out_scores}")

    out_metrics = REPORTS_PATH / f"fraud_metrics_{batch_path.stem}.csv"
    pd.DataFrame([metrics]).to_csv(out_metrics, index=False)
    print(f"[model_monitor] saved metrics -> {out_metrics}")

    return metrics


if __name__ == "__main__":
    sample_batch = PROCESSED_PATH / "transaction_features_sample.parquet"
    run_model_monitor(sample_batch)
