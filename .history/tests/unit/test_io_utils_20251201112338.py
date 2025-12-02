# src/utils/io_utils.py

from pathlib import Path
from typing import Union

import pandas as pd


PathLike = Union[str, Path]


def save_parquet(df: pd.DataFrame, path: PathLike) -> None:
    """
    Save a DataFrame to a parquet file, creating parent folders if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_parquet(path: PathLike) -> pd.DataFrame:
    """
    Load a parquet file into a DataFrame.

    Used by integration and e2e tests to verify that our feature tables exist
    and are readable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)
