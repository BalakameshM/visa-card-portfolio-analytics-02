# tests/conftest.py

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pytest

# -------------------------------------------------
# Make "src" importable in tests (fixes ModuleNotFoundError)
# -------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # D:/visa_card_portfolio_analytics
sys.path.insert(0, str(PROJECT_ROOT))


# ------------- Shared fixtures -------------------

@pytest.fixture
def sample_txn_df() -> pd.DataFrame:
    """Small dummy transaction dataframe used in multiple tests."""
    data = {
        "transaction_id": [1, 2, 3, 4],
        "amount": [10.0, 20.0, 30.0, 40.0],
        "mcc": [5411, 5411, 5912, 5999],
        "fraud_flag": [0, 1, 0, 1],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_labels_scores() -> Dict[str, np.ndarray]:
    """
    Dummy true labels, predicted labels and scores
    for fraud metrics tests.
    """
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.9, 0.2, 0.4, 0.6, 0.8])
    return {"y_true": y_true, "y_pred": y_pred, "y_score": y_score}


@pytest.fixture
def tmp_parquet_path(tmp_path: Path) -> Path:
    """Temporary parquet file path used in IO tests."""
    return tmp_path / "test.parquet"
