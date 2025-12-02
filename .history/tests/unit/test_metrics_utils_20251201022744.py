# tests/unit/test_metrics_utils.py

import numpy as np
import pytest

from src.utils import metrics


def test_compute_fraud_metrics_keys(sample_labels_scores):
    """compute_fraud_metrics should return the expected metric keys."""
    res = metrics.compute_fraud_metrics(
        y_true=sample_labels_scores["y_true"],
        y_pred=sample_labels_scores["y_pred"],
        y_score=sample_labels_scores["y_score"],
    )

    for key in ["precision", "recall", "f1", "roc_auc"]:
        assert key in res, f"{key} not found in results"


def test_compute_fraud_metrics_value_ranges(sample_labels_scores):
    """All returned metric values should be between 0 and 1."""
    res = metrics.compute_fraud_metrics(
        y_true=sample_labels_scores["y_true"],
        y_pred=sample_labels_scores["y_pred"],
        y_score=sample_labels_scores["y_score"],
    )

    for name, value in res.items():
        assert 0.0 <= value <= 1.0, f"{name} out of [0,1] range: {value}"


def test_compute_fraud_metrics_handles_all_zero_predictions():
    """Robustness: if all predictions are 0, function should still run."""
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 0, 0, 0])
    y_score = np.array([0.1, 0.2, 0.3, 0.4])

    res = metrics.compute_fraud_metrics(y_true, y_pred, y_score)

    # precision/recall might be 0.0, but function should not crash
    assert isinstance(res, dict)
