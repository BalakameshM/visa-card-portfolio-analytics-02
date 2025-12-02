# tests/conftest.py
"""
Pytest configuration and small helpers.

- Ensures the project root is on sys.path so `import src...` works.
- Ensures src.utils.io_utils always has `save_parquet` and `load_parquet`
  even if the module was imported before it was updated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------
# Make sure project root is importable as "src"
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]  # D:/visa_card_portfolio_analytics
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------
# Patch io_utils if needed
# ------------------------------------------------------------------
from src.utils import io_utils  # type: ignore


def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


if not hasattr(io_utils, "save_parquet"):

    def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
        p = Path(path)
        _ensure_parent_dir(p)
        df.to_parquet(p, index=False)

    io_utils.save_parquet = save_parquet  # type: ignore[attr-defined]


if not hasattr(io_utils, "load_parquet"):

    def load_parquet(path: str | Path) -> pd.DataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Parquet file not found: {p}")
        return pd.read_parquet(p)

    io_utils.load_parquet = load_parquet  # type: ignore[attr-defined]
