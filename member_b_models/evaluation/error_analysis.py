"""Summarize false positives and false negatives for offline review."""
import numpy as np
from member_b_models.evaluation.feature_attribution import top_features


def error_summary(y_true, probabilities, threshold=0.5, limit=20,
                  X=None, feature_names=None, model=None):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()
    if len(y) != len(p):
        raise ValueError("y_true and probabilities must have equal lengths.")
    if X is not None and len(X) != len(y):
        raise ValueError("X must have the same number of rows as y_true.")
    if feature_names is not None and X is not None:
        if np.asarray(X).ndim != 2 or np.asarray(X).shape[1] != len(feature_names):
            raise ValueError("feature_names length must match the feature count in X.")

    pred = (p >= threshold).astype(int)
    fp = np.flatnonzero((y == 0) & (pred == 1))
    fn = np.flatnonzero((y == 1) & (pred == 0))

    def records(indices):
        result = []
        for i in indices[:limit]:
            item = {"index": int(i), "score": float(p[i])}
            if X is not None:
                row = np.asarray(X)[i]
                if feature_names is not None:
                    item["feature_values"] = {
                        name: float(row[j]) for j, name in enumerate(feature_names)
                    }
                if model is not None and feature_names is not None:
                    item["top_features"] = top_features(
                        model, np.asarray(X)[i:i + 1], feature_names,
                        top_k=min(5, len(feature_names))
                    )
            result.append(item)
        return result

    return {
        "false_positives": records(fp),
        "false_negatives": records(fn),
        "false_positive_count": int(len(fp)),
        "false_negative_count": int(len(fn)),
    }
