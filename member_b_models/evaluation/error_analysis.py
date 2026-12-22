"""Summarize false positives and false negatives for offline review."""
import numpy as np


def error_summary(y_true, probabilities, threshold=0.5, limit=20):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()
    pred = (p >= threshold).astype(int)
    fp = np.flatnonzero((y == 0) & (pred == 1))
    fn = np.flatnonzero((y == 1) & (pred == 0))
    return {"false_positives": [{"index": int(i), "score": float(p[i])} for i in fp[:limit]],
            "false_negatives": [{"index": int(i), "score": float(p[i])} for i in fn[:limit]],
            "false_positive_count": int(len(fp)), "false_negative_count": int(len(fn))}
