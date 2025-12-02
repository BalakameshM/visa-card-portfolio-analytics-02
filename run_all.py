# run_all.py
"""
Simple orchestrator script for the Visa Card Portfolio Analytics project.

Current pipeline:
1. Load raw data (transactions, customers, cards, merchants).
2. Print basic shapes (sanity check).
3. Train all models (customer segments, card risk, fraud/anomaly).

Note:
- This script assumes that your feature-engineering notebooks / scripts
  have already produced the processed parquet features used by train.py.
- Later we can extend this to call preprocessing + feature building as well.
"""

from pathlib import Path
import sys

# --------------------------------------------------------------------------------------
# Ensure we can import the src package
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent  # D:/visa_card_portfolio_analytics
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Now these imports will work
from src.data.load_data import load_all
from src.models.train import train_all


def main() -> None:
    print("=== STEP 1: Load raw data ===")
    tx, cust, cards, merch = load_all()
    print(f"Transactions : {tx.shape}")
    print(f"Customers    : {cust.shape}")
    print(f"Cards        : {cards.shape}")
    print(f"Merchants    : {merch.shape}")

    print("\n=== STEP 2: Train models ===")
    train_all()

    print("\n Pipeline finished successfully.")


if __name__ == "__main__":
    main()
