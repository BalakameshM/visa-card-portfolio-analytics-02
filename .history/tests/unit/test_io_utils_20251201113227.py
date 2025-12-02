# src/utils/io_utils.py

from pathlib import Path
import pandas as pd


def ensure_parent_dir(path: Path) -> None:
    """Create parent directory if it does not exist."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: Path | str) -> None:
    """
    Save a DataFrame to parquet.
    Ensures the folder exists before writing.
    """
    path = Path(path)
    ensure_parent_dir(path)
    df.to_parquet(path, index=False)


def load_parquet(path: Path | str) -> pd.DataFrame:
    """
    Load parquet file into a DataFrame.
    Thin wrapper so tests & pipeline use a common IO layer.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)
