"""
Run the entire VISA Card Portfolio Analytics Pipeline end-to-end

Steps:
1. Load raw data
2. Preprocess
3. Build features (customer, card, merchant, transactions)
4. Train models (segmentation, card risk, fraud)
5. Produce risk tables & fraud scores
6. Log everything into MLflow

Usage:
    python run_all.py
"""

from pathlib import Path
import mlflow

# -----------------------------
# 1. Import internal pipeline modules
# -----------------------------
from src.data.load_data import load_raw_data
from src.data.preprocess import preprocess_all
from src.features.build_features import build_all_features
from src.models.train import train_all


# -----------------------------
# Configure MLflow globally
# -----------------------------
ROOT = Path(__file__).resolve().parent
MLRUNS = ROOT / "mlruns"
mlflow.set_tracking_uri(f"file://{MLRUNS.resolve()}")
mlflow.set_experiment("visa_card_portfolio_pipeline")


def run_pipeline():
    print("\n==============================")
    print(" VISA PORTFOLIO PIPELINE RUN")
    print("==============================\n")

    with mlflow.start_run(run_name="full_pipeline_run"):

        # -----------------------------
        # Step 1: Load raw data
        # -----------------------------
        print(" Loading raw data...")
        mlflow.log_param("step_1", "loading_raw_data")
        load_raw_data()

        # -----------------------------
        # Step 2: Preprocess
        # -----------------------------
        print(" Preprocessing data...")
        mlflow.log_param("step_2", "preprocess_data")
        preprocess_all()

        # -----------------------------
        # Step 3: Build features
        # -----------------------------
        print(" Building customer/card/merchant/txn features...")
        mlflow.log_param("step_3", "build_features")
        build_all_features()

        # -----------------------------
        # Step 4: Train models (ALL)
        # -----------------------------
        print(" Training all ML models...")
        mlflow.log_param("step_4", "training_models")
        train_all()

        # -----------------------------
        # DONE
        # -----------------------------
        print("\n COMPLETE: Full pipeline executed successfully!")
        mlflow.log_param("status", "success")


if __name__ == "__main__":
    run_pipeline()
