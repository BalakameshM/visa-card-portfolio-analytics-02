# src/monitoring/data_drift.py

from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = ROOT / "data" / "processed"
REPORTS_PATH = ROOT / "src" / "monitoring" / "reports"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

REFERENCE_FILE = PROCESSED_PATH / "transaction_features_sample.parquet"


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for 1D numeric features."""
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    # same bins for both
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.quantile(expected, quantiles)

    e_counts, _ = np.histogram(expected, bins=cuts)
    a_counts, _ = np.histogram(actual, bins=cuts)

    # convert to proportions & avoid zeros
    e_perc = e_counts / e_counts.sum()
    a_perc = a_counts / a_counts.sum()

    e_perc = np.clip(e_perc, 1e-6, None)
    a_perc = np.clip(a_perc, 1e-6, None)

    psi_value = np.sum((a_perc - e_perc) * np.log(a_perc / e_perc))
    return float(psi_value)


def compute_drift(
    new_data: pd.DataFrame,
    feature_cols: List[str],
    psi_threshold: float = 0.2,
) -> pd.DataFrame:
    """
    Compare new_data with reference sample using PSI.
    Returns a table with PSI and drift_flag per feature.
    """
    ref = pd.read_parquet(REFERENCE_FILE)

    rows = []
    for col in feature_cols:
        if col not in ref.columns or col not in new_data.columns:
            continue

        ref_col = pd.to_numeric(ref[col], errors="coerce").dropna()
        new_col = pd.to_numeric(new_data[col], errors="coerce").dropna()

        if len(ref_col) == 0 or len(new_col) == 0:
            continue

        psi = _psi(ref_col, new_col)
        rows.append(
            {
                "feature": col,
                "psi": psi,
                "drift_flag": int(psi >= psi_threshold),
            }
        )

    drift_df = pd.DataFrame(rows)
    return drift_df


def run_drift_check(new_batch_path: Path) -> pd.DataFrame:
    """Convenience entry point for CLI / Airflow."""
    new_df = pd.read_parquet(new_batch_path)

    feature_cols = [
        "amount",
        "txn_year",
        "txn_month",
        "txn_dayofweek",
        "txn_is_weekend",
    ]

    drift_df = compute_drift(new_df, feature_cols)

    out_path = REPORTS_PATH / f"data_drift_{new_batch_path.stem}.csv"
    drift_df.to_csv(out_path, index=False)
    print(f"[data_drift] saved report -> {out_path}")

    return drift_df


if __name__ == "__main__":
    # for manual testing – reuse reference file (should show PSI ~ 0)
    run_drift_check(REFERENCE_FILE)
