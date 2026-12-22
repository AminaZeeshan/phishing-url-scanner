import numpy as np
from member_b_models.evaluation.metrics import binary_metrics, confusion_matrix
from member_b_models.evaluation.threshold_tuning import select_threshold_at_max_fpr


def test_confusion_matrix_counts():
    result = confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1])
    assert result == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_metrics_are_finite_for_two_classes():
    result = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9], 0.5)
    assert result["roc_auc"] == 0.75
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert 0.0 <= result["brier_score"] <= 1.0


def test_threshold_respects_validation_fpr_constraint():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.9])
    selected = select_threshold_at_max_fpr(y, p, max_fpr=0.25)
    assert selected["fpr"] <= 0.25
    assert selected["recall"] == 1.0
