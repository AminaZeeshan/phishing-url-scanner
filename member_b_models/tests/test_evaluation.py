import numpy as np
from member_b_models.evaluation.metrics import binary_metrics, confusion_matrix
from member_b_models.evaluation.threshold_tuning import (
    select_threshold_at_max_fpr, risk_tier_thresholds
)
from member_b_models.evaluation.feature_attribution import (
    feature_contributions, top_features, global_feature_importance
)
from member_b_models.evaluation.error_analysis import error_summary
from member_b_models.models.logistic_regression import LogisticRegression
from member_b_models.models.neural_network import MLP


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


def test_risk_tiers_are_ordered_and_validation_derived():
    y = np.array([0] * 10 + [1] * 10)
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
                  0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.99])
    tiers = risk_tier_thresholds(y, p)
    assert tiers["low_to_medium"] <= tiers["medium_to_high"]
    assert tiers["validation_fpr_at_low_to_medium"] <= 0.05
    assert tiers["validation_fpr_at_medium_to_high"] <= 0.01


def test_logistic_feature_attribution_and_error_details():
    model = LogisticRegression()
    model.weights = np.array([[2.0], [-1.0]])
    X = np.array([[1.0, 2.0], [0.5, -1.0]])
    names = ["length", "digits"]
    contributions = feature_contributions(model, X)
    assert np.allclose(contributions[0], [2.0, -2.0])
    assert top_features(model, X, names, row_index=0, top_k=1)[0]["feature"] in names
    importance = global_feature_importance(model, X, names)
    assert len(importance) == 2
    summary = error_summary(
        [0, 1], [0.8, 0.2], threshold=0.5, X=X,
        feature_names=names, model=model
    )
    assert summary["false_positive_count"] == 1
    assert summary["false_negative_count"] == 1
    assert "top_features" in summary["false_positives"][0]


def test_mlp_feature_attribution_shape_and_finite_values():
    model = MLP(layer_sizes=(2, 3, 2, 1), random_state=7)
    model.initialize_parameters()
    X = np.array([[0.2, -0.4], [1.0, 0.5]])
    contributions = feature_contributions(model, X)
    assert contributions.shape == X.shape
    assert np.all(np.isfinite(contributions))
