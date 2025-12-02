# src/utils/io_utils.py

from pathlib import Path
from typing import Union

import pandas as pd


PathLike = Union[str, Path]


def save_parquet(df: pd.DataFrame, path: PathLike) -> None:
    """
    Save a DataFrame to a parquet file.

    - Ensures parent directories exist.
    - Overwrites the file if it already exists.
    """
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(path, index=False)


def load_parquet(path: PathLike) -> pd.DataFrame:
    """
    Load a parquet file into a DataFrame.
    """
    path = Path(path)
    return pd.read_parquet(path)
