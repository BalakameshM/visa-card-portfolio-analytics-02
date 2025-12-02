# tests/unit/test_io_utils.py

from pathlib import Path

import pandas as pd

from src.utils import io_utils


def test_save_and_load_parquet_roundtrip(sample_txn_df, tmp_parquet_path):
    """DataFrame -> parquet -> DataFrame should be identical (up to column order)."""
    # Save
    io_utils.save_parquet(sample_txn_df, tmp_parquet_path)

    assert tmp_parquet_path.exists(), "Parquet file was not created."

    # Load
    loaded = io_utils.load_parquet(tmp_parquet_path)

    # Sort columns to avoid order issues when comparing
    pd.testing.assert_frame_equal(
        sample_txn_df.sort_index(axis=1),
        loaded.sort_index(axis=1),
        check_dtype=False,
    )


def test_save_parquet_creates_parent_dirs(tmp_path):
    """save_parquet should create parent directories if they don't exist."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    target_path = tmp_path / "nested" / "folder" / "data.parquet"

    io_utils.save_parquet(df, target_path)

    assert target_path.exists()
    loaded = io_utils.load_parquet(target_path)
    assert len(loaded) == 3
