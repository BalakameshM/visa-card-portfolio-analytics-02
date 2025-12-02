# tests/unit/test_validation_utils.py

import pandas as pd
import pytest

from src.utils import validation


def test_validate_required_columns_pass(sample_txn_df):
    """Should not raise when all required columns are present."""
    validation.validate_required_columns(
        sample_txn_df,
        required_cols=["transaction_id", "amount", "mcc"],
    )


def test_validate_required_columns_fail(sample_txn_df):
    """Should raise ValueError when a required column is missing."""
    with pytest.raises(ValueError):
        validation.validate_required_columns(
            sample_txn_df,
            required_cols=["transaction_id", "amount", "non_existing_col"],
        )


def test_validate_no_missing_pass():
    """Should pass when there are no NaNs in the given columns."""
    df = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [0.1, 0.2, 0.3],
        }
    )
    validation.validate_no_missing(df, cols=["a", "b"])


def test_validate_no_missing_fail():
    """Should raise when NaNs are present in the specified columns."""
    df = pd.DataFrame(
        {
            "a": [1, None, 3],
            "b": [0.1, 0.2, 0.3],
        }
    )

    with pytest.raises(ValueError):
        validation.validate_no_missing(df, cols=["a"])
