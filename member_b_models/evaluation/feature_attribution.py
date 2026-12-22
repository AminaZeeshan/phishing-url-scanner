"""Simple transparent top-k feature attribution for linear and MLP models."""
import numpy as np


def top_features(model, X, feature_names, row_index=0, top_k=5):
    x = np.asarray(X, dtype=float)[row_index]
    names = list(feature_names)
    if len(names) != len(x):
        raise ValueError("feature_names length must match the model input width.")
    if hasattr(model, "weights") and model.weights is not None:
        contributions = x * model.weights.ravel()
    elif hasattr(model, "parameters") and model.parameters:
        # First-layer contribution is a transparent input-sensitivity proxy, not SHAP.
        w1 = model.parameters["W1"]
        contributions = x * np.mean(w1, axis=1)
    else:
        raise ValueError("Model must be fitted before attribution.")
    order = np.argsort(np.abs(contributions))[::-1][:top_k]
    return [{"feature": names[i], "contribution": float(contributions[i])}
            for i in order]
