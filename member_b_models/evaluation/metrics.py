"""Binary classification metrics implemented with NumPy only."""
import numpy as np


def confusion_matrix(y_true, y_pred):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_pred, dtype=int).ravel()
    return {"tn": int(np.sum((y == 0) & (p == 0))),
            "fp": int(np.sum((y == 0) & (p == 1))),
            "fn": int(np.sum((y == 1) & (p == 0))),
            "tp": int(np.sum((y == 1) & (p == 1)))}


def binary_metrics(y_true, probabilities, threshold=0.5):
    y = np.asarray(y_true, dtype=int).ravel()
    scores = np.asarray(probabilities, dtype=float).ravel()
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    specificity = tn / max(tn + fp, 1)
    brier = float(np.mean((scores-y)**2))
    return {"threshold": float(threshold), **cm,
            "accuracy": (tp+tn)/max(len(y), 1), "precision": precision,
            "recall": recall, "f1": 2*precision*recall/max(precision+recall, 1e-12),
            "fpr": fpr, "specificity": specificity, "brier_score": brier,
            "roc_auc": roc_auc_score(y, scores), "pr_auc": pr_auc_score(y, scores)}


def roc_auc_score(y_true, scores):
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    pos, neg = np.sum(y == 1), np.sum(y == 0)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rank_sum = ranks[y == 1].sum()
    return float((rank_sum - pos*(pos+1)/2) / (pos*neg))


def pr_auc_score(y_true, scores):
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    positives = np.sum(y == 1)
    if positives == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    precision = tp / np.maximum(tp+fp, 1)
    recall = tp / positives
    # Average precision: area of the step-wise precision-recall curve.
    return float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))
