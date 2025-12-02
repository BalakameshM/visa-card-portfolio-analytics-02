# src/utils/io_utils.py

from pathlib import Path
import pandas as pd

def ensure_parent_dir(path: Path):
    """Create parent directory if it does not exist."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_parquet(df: pd.DataFrame, path: Path):
    """
    Save a DataFrame to parquet.
    Ensures the folder exists before writing.
    """
    ensure_parent_dir(path)
    df.to_parquet(path, index=False)


def load_parquet(path: Path) -> pd.DataFrame:
    """
    Load parquet file into DataFrame.
    Wrapper for consistency & testability.
    """
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")
    return pd.read_parquet(path)
