from pathlib import Path
from typing import Tuple
import pandas as pd
import json

#project root
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"


def load_transactions() -> pd.DataFrame:
    """
    Load raw transactions.

    Adjust filenames / formats based on your actual raw data.
    """
    path = RAW_DIR / "transactions_data.csv"
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    return df


def load_customers() -> pd.DataFrame:
    path = RAW_DIR / "users_data.csv"
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    return df


def load_cards() -> pd.DataFrame:
    path = RAW_DIR / "cards_data.csv"
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    return df


def load_merchants() -> pd.DataFrame:
    path = RAW_DIR / "mcc_codes.json"

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    
    if isinstance(data, list):
        df = pd.DataFrame(data)


    elif isinstance(data, dict):
        df = pd.DataFrame(
            [{"mcc": int(k), "merchant_category": v} for k, v in data.items()]
        )

    else:
        raise ValueError(f"Unsupported JSON structure in {path}")

    return df


def load_all() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function: load all 4 main tables.
    """
    tx = load_transactions()
    cust = load_customers()
    cards = load_cards()
    merch = load_merchants()
    return tx, cust, cards, merch


if __name__ == "__main__":
    tx, cust, cards, merch = load_all()
    print("Transactions:", tx.shape)
    print("Customers   :", cust.shape)
    print("Cards       :", cards.shape)
    print("Merchants   :", merch.shape)