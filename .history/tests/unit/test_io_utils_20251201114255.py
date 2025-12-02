# src/utils/io_utils.py

from pathlib import Path
import pandas as pd


def ensure_parent_dir(path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: Path | str) -> None:
    p = Path(path)
    ensure_parent_dir(p)
    df.to_parquet(p, index=False)


def load_parquet(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")
    return pd.read_parquet(p)
