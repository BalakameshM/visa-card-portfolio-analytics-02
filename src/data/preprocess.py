# src/data/preprocess.py

import sys
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# FIX: Make project root importable
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

# --------------------------------------------------
# Import with ABSOLUTE import (NOT relative)
# --------------------------------------------------
from src.data.load_data import load_all

PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def build_master_dataset() -> pd.DataFrame:

    tx, cust, cards, merch = load_all()

    # ---------- BEGIN: CORRECT MERGE LOGIC ----------

    # 1. Rename IDs as in notebook
    cards = cards.rename(columns={"id": "card_id"}).drop(columns=["client_id"])
    cust = cust.rename(columns={"id": "client_id"})
    tx = tx.rename(columns={"id": "transaction_id"})

    # 2. Merge transactions + cards
    tx_cards = tx.merge(
        cards,
        on="card_id",
        how="left",
        validate="m:1"
    )

    # 3. Merge with users
    df = tx_cards.merge(
        cust,
        on="client_id",
        how="left",
        validate="m:1"
    )

    # 4. Add MCC mapping
    merchant_mapping = dict(zip(
    merch["mcc"].astype(int),
    merch["merchant_category"]
))

    df["mcc_category"] = df["mcc"].map(merchant_mapping).fillna("Unknown_MCC")


    # ---------- END: CORRECT MERGE LOGIC ----------

    out_path = PROCESSED_DIR / "master_file.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved master dataset to {out_path} with shape {df.shape}")
    return df


if __name__ == "__main__":
    build_master_dataset()
