"""Choose decision thresholds using validation data only."""
import numpy as np


def select_threshold_at_max_fpr(y_true, probabilities, max_fpr=0.05):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()
    if len(y) != len(p) or not np.any(y == 0) or not np.any(y == 1):
        raise ValueError("Validation labels must contain both classes and match scores.")
    candidates = np.unique(np.r_[0.0, p, 1.0])
    feasible = []
    for threshold in candidates:
        pred = p >= threshold
        fpr = np.sum(pred & (y == 0)) / np.sum(y == 0)
        recall = np.sum(pred & (y == 1)) / np.sum(y == 1)
        if fpr <= max_fpr:
            feasible.append((recall, -fpr, float(threshold), float(fpr)))
    if not feasible:
        threshold = float(np.nextafter(p.max(), np.inf))
        return {"threshold": threshold, "recall": 0.0, "fpr": 0.0, "max_fpr": max_fpr}
    recall, neg_fpr, threshold, fpr = max(feasible)
    return {"threshold": threshold, "recall": recall, "fpr": fpr, "max_fpr": float(max_fpr)}


def risk_tier_thresholds(y_true, validation_probabilities):
    """Return validation-derived boundaries for low/medium/high risk.

    Low-to-medium is the max-recall operating threshold at <=5% FPR.
    Medium-to-high is the max-recall operating threshold at <=1% FPR.
    These are policy tiers, not calibrated probabilities.
    """
    at_five = select_threshold_at_max_fpr(y_true, validation_probabilities, 0.05)
    at_one = select_threshold_at_max_fpr(y_true, validation_probabilities, 0.01)
    low_to_medium = min(at_five["threshold"], at_one["threshold"])
    medium_to_high = max(at_five["threshold"], at_one["threshold"])
    return {
        "low_to_medium": float(low_to_medium),
        "medium_to_high": float(medium_to_high),
        "validation_fpr_at_low_to_medium": float(at_five["fpr"]),
        "validation_recall_at_low_to_medium": float(at_five["recall"]),
        "validation_fpr_at_medium_to_high": float(at_one["fpr"]),
        "validation_recall_at_medium_to_high": float(at_one["recall"]),
        "note": "Boundaries are selected on validation data; tiers are not calibrated probabilities."
    }
