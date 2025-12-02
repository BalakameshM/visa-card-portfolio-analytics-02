# src/utils/validation.py

from typing import Iterable, List

import pandas as pd


def validate_required_columns(df: pd.DataFrame, required_cols: Iterable[str]) -> None:
    """
    Ensure that all `required_cols` are present in `df`.

    Raises:
        ValueError if any column is missing.
    """
    required_cols = list(required_cols)
    missing: List[str] = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_no_missing(df: pd.DataFrame, cols: Iterable[str]) -> None:
    """
    Ensure that there are no NaN values in the specified columns.

    Raises:
        ValueError if NaNs are found.
    """
    cols = list(cols)
    if df[cols].isna().any().any():
        raise ValueError(f"NaN values found in columns: {cols}")
