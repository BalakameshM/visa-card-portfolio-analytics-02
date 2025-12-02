# src/utils/io_utils.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


# --------------------------------------------------------------------------------------
# Core helpers
# --------------------------------------------------------------------------------------


def ensure_parent_dir(path: Path | str) -> None:
    """
    Create parent directory for the given path if it does not exist.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: Path | str) -> None:
    """
    Save a DataFrame to parquet.
    Ensures the folder exists before writing.
    """
    p = Path(path)
    ensure_parent_dir(p)
    df.to_parquet(p, index=False)


def load_parquet(path: Path | str) -> pd.DataFrame:
    """
    Load parquet file into a DataFrame.
    Thin wrapper so tests & pipeline use a common IO layer.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")
    return pd.read_parquet(p)


# --------------------------------------------------------------------------------------
# Safety net: if, for any strange reason, attribute lookup fails,
# provide load_parquet / save_parquet via __getattr__. This guarantees
# that `io_utils.load_parquet` works in tests even if Python's import
# cache is being weird.
# --------------------------------------------------------------------------------------


def __getattr__(name: str) -> Any:  # pragma: no cover - defensive
    if name == "save_parquet":
        return save_parquet
    if name == "load_parquet":
        return load_parquet
    raise AttributeError(f"module 'src.utils.io_utils' has no attribute {name!r}")


__all__ = ["ensure_parent_dir", "save_parquet", "load_parquet"]
