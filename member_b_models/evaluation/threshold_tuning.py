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


def risk_tier_thresholds(validation_probabilities):
    p = np.asarray(validation_probabilities, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("Validation probabilities cannot be empty.")
    low, high = np.quantile(p, [0.50, 0.90])
    return {"low_to_medium": float(low), "medium_to_high": float(high)}
