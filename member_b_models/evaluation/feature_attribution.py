"""Transparent first-order feature attribution for trained NumPy models.

Contributions explain the model logit locally; they are not causal explanations
and are not SHAP values.
"""
import numpy as np


def feature_contributions(model, X):
    """Return signed per-row contributions to the model logit.

    Inputs are expected to use the same standardized feature space used in
    training. A zero baseline therefore represents the training mean.
    """
    x = np.asarray(X, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)

    if hasattr(model, "weights") and model.weights is not None:
        return x * model.weights.ravel()

    if hasattr(model, "parameters") and model.parameters:
        _, cache = model.forward(x, return_cache=True)
        last = len(model.layer_sizes) - 1
        grad = np.broadcast_to(
            model.parameters[f"W{last}"].T, (len(x), model.layer_sizes[-2])
        ).copy()
        for layer in range(last - 1, 0, -1):
            grad *= (cache[f"Z{layer}"] > 0)
            grad = grad @ model.parameters[f"W{layer}"].T
        return x * grad

    raise ValueError("Model must be fitted or loaded before attribution.")


def top_features(model, X, feature_names, row_index=0, top_k=5):
    x = np.asarray(X, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    names = list(feature_names)
    if len(names) != x.shape[1]:
        raise ValueError("feature_names length must match the model input width.")
    if not 1 <= top_k <= len(names):
        raise ValueError("top_k must be between 1 and the feature count.")
    contributions = feature_contributions(model, x)[row_index]
    order = np.argsort(np.abs(contributions))[::-1][:top_k]
    return [
        {"feature": names[i], "contribution": float(contributions[i])}
        for i in order
    ]


def global_feature_importance(model, X, feature_names, batch_size=2048):
    """Rank features by mean absolute logit contribution over a dataset."""
    x = np.asarray(X, dtype=np.float64)
    names = list(feature_names)
    if x.ndim != 2 or x.shape[1] != len(names):
        raise ValueError("X must be 2D and align with feature_names.")
    totals = np.zeros(x.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(x), batch_size):
        contributions = feature_contributions(model, x[start:start + batch_size])
        totals += np.abs(contributions).sum(axis=0)
        count += len(contributions)
    means = totals / max(count, 1)
    order = np.argsort(means)[::-1]
    return [
        {"feature": names[i], "mean_absolute_contribution": float(means[i])}
        for i in order
    ]
