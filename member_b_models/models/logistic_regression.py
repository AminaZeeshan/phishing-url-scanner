"""NumPy-only binary logistic regression for URL classification."""
from pathlib import Path
import json
import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.05, epochs=1000, l2=0.01,
                 class_weight=None, random_state=42):
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.class_weight = ({int(k): float(v) for k, v in class_weight.items()} if class_weight is not None else None)
        self.random_state = int(random_state)
        self.weights = None
        self.bias = 0.0
        self.history = []

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def initialize_parameters(self, n_features):
        self.weights = np.zeros((int(n_features), 1), dtype=np.float64)
        self.bias = 0.0

    def _sample_weights(self, y):
        if self.class_weight is None:
            return np.ones_like(y, dtype=np.float64)
        neg = float(self.class_weight.get(0, 1.0))
        pos = float(self.class_weight.get(1, 1.0))
        return np.where(y == 1, pos, neg).astype(np.float64)

    def forward(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.sigmoid(X @ self.weights + self.bias)

    def loss(self, y, probabilities):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        p = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
        sw = self._sample_weights(y)
        data_loss = -np.sum(sw * (y * np.log(p) + (1-y) * np.log(1-p))) / max(sw.sum(), 1e-12)
        return float(data_loss + (self.l2 / 2.0) * np.sum(self.weights ** 2))

    def gradients(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        p = self.forward(X)
        sw = self._sample_weights(y)
        denom = max(sw.sum(), 1e-12)
        dz = sw * (p - y) / denom
        dw = X.T @ dz + self.l2 * self.weights
        db = float(np.sum(dz))
        return dw, db

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("X must be a non-empty 2D array aligned with y.")
        self.initialize_parameters(X.shape[1])
        self.history = []
        for epoch in range(self.epochs):
            dw, db = self.gradients(X, y)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            train_loss = self.loss(y, self.forward(X))
            record = {"epoch": epoch + 1, "train_loss": train_loss}
            if X_val is not None and y_val is not None:
                vy = np.asarray(y_val).reshape(-1, 1)
                record["val_loss"] = self.loss(vy, self.forward(X_val))
            self.history.append(record)
        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise RuntimeError("Model has not been fitted or loaded.")
        return self.forward(X).ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= float(threshold)).astype(np.int64)

    def save(self, path):
        if self.weights is None:
            raise RuntimeError("Cannot save an unfitted model.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, weights=self.weights, bias=np.array(self.bias),
                            config=np.array(json.dumps({
                                "learning_rate": self.learning_rate, "epochs": self.epochs,
                                "l2": self.l2, "class_weight": self.class_weight,
                                "random_state": self.random_state})))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            cfg = json.loads(str(data["config"].item()))
            model = cls(**cfg)
            model.weights = data["weights"].copy()
            model.bias = float(data["bias"])
        return model
