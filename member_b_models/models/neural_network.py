"""From-scratch NumPy MLP: input -> 64 ReLU -> 32 ReLU -> sigmoid."""
from pathlib import Path
import json
import numpy as np


class MLP:
    def __init__(self, layer_sizes=(28, 64, 32, 1), learning_rate=0.001,
                 epochs=100, batch_size=256, l2=1e-4, class_weight=None,
                 patience=10, random_state=42, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.layer_sizes = tuple(int(v) for v in layer_sizes)
        if len(self.layer_sizes) != 4 or self.layer_sizes[-1] != 1:
            raise ValueError("Expected architecture (input_features, 64, 32, 1).")
        self.learning_rate, self.epochs = float(learning_rate), int(epochs)
        self.batch_size, self.l2 = int(batch_size), float(l2)
        self.class_weight = ({int(k): float(v) for k, v in class_weight.items()} if class_weight is not None else None)
        self.patience = int(patience)
        self.random_state = int(random_state)
        self.beta1, self.beta2, self.epsilon = float(beta1), float(beta2), float(epsilon)
        self.parameters, self.history = {}, []
        self._adam_t = 0

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def initialize_parameters(self):
        rng = np.random.default_rng(self.random_state)
        self.parameters = {}
        for layer, (fan_in, fan_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:]), 1):
            self.parameters[f"W{layer}"] = rng.normal(
                0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.parameters[f"b{layer}"] = np.zeros((1, fan_out), dtype=np.float64)
        self._adam_m = {k: np.zeros_like(v) for k, v in self.parameters.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.parameters.items()}
        self._adam_t = 0

    def _sample_weights(self, y):
        if self.class_weight is None:
            return np.ones_like(y, dtype=np.float64)
        return np.where(y == 1, float(self.class_weight.get(1, 1.0)),
                        float(self.class_weight.get(0, 1.0))).astype(np.float64)

    def forward(self, X, return_cache=False):
        a = np.asarray(X, dtype=np.float64)
        cache = {"A0": a}
        hidden_count = len(self.layer_sizes) - 2
        for layer in range(1, hidden_count + 1):
            z = a @ self.parameters[f"W{layer}"] + self.parameters[f"b{layer}"]
            a = np.maximum(0.0, z)
            cache[f"Z{layer}"], cache[f"A{layer}"] = z, a
        out_layer = len(self.layer_sizes) - 1
        z = a @ self.parameters[f"W{out_layer}"] + self.parameters[f"b{out_layer}"]
        probs = self.sigmoid(z)
        cache[f"Z{out_layer}"], cache[f"A{out_layer}"] = z, probs
        return (probs, cache) if return_cache else probs

    def loss(self, y, probabilities):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        p = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
        sw = self._sample_weights(y)
        data_loss = -np.sum(sw * (y*np.log(p) + (1-y)*np.log(1-p))) / max(sw.sum(), 1e-12)
        penalty = sum(np.sum(self.parameters[k] ** 2) for k in self.parameters if k.startswith("W"))
        return float(data_loss + (self.l2 / 2.0) * penalty)

    def compute_gradients(self, X, y):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        probs, cache = self.forward(X, return_cache=True)
        sw = self._sample_weights(y)
        denom = max(sw.sum(), 1e-12)
        delta = sw * (probs - y) / denom
        grads = {}
        last = len(self.layer_sizes) - 1
        for layer in range(last, 0, -1):
            grads[f"W{layer}"] = cache[f"A{layer-1}"].T @ delta + self.l2*self.parameters[f"W{layer}"]
            grads[f"b{layer}"] = np.sum(delta, axis=0, keepdims=True)
            if layer > 1:
                delta = (delta @ self.parameters[f"W{layer}"].T) * (cache[f"Z{layer-1}"] > 0)
        return grads

    def _adam_step(self, grads):
        self._adam_t += 1
        for key, grad in grads.items():
            self._adam_m[key] = self.beta1*self._adam_m[key] + (1-self.beta1)*grad
            self._adam_v[key] = self.beta2*self._adam_v[key] + (1-self.beta2)*(grad**2)
            m_hat = self._adam_m[key] / (1-self.beta1**self._adam_t)
            v_hat = self._adam_v[key] / (1-self.beta2**self._adam_t)
            self.parameters[key] -= self.learning_rate*m_hat/(np.sqrt(v_hat)+self.epsilon)

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("X must be a non-empty 2D array aligned with y.")
        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError(f"Expected {self.layer_sizes[0]} features, received {X.shape[1]}.")
        self.initialize_parameters()
        rng = np.random.default_rng(self.random_state)
        best_loss, best_params, stale = np.inf, None, 0
        self.history = []
        for epoch in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                idx = order[start:start+self.batch_size]
                self._adam_step(self.compute_gradients(X[idx], y[idx]))
            train_loss = self.loss(y, self.forward(X))
            record = {"epoch": epoch+1, "train_loss": train_loss}
            monitor = train_loss
            if X_val is not None and y_val is not None:
                vy = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)
                monitor = self.loss(vy, self.forward(X_val))
                record["val_loss"] = monitor
            self.history.append(record)
            if monitor < best_loss - 1e-8:
                best_loss, stale = monitor, 0
                best_params = {k: v.copy() for k, v in self.parameters.items()}
            else:
                stale += 1
                if X_val is not None and stale >= self.patience:
                    break
        if best_params is not None:
            self.parameters = best_params
        return self

    def predict_proba(self, X):
        if not self.parameters:
            raise RuntimeError("Model has not been fitted or loaded.")
        return self.forward(X).ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= float(threshold)).astype(np.int64)

    def save(self, path):
        if not self.parameters:
            raise RuntimeError("Cannot save an unfitted model.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in self.parameters.items()}
        payload["config"] = np.array(json.dumps({
            "layer_sizes": self.layer_sizes, "learning_rate": self.learning_rate,
            "epochs": self.epochs, "batch_size": self.batch_size, "l2": self.l2,
            "class_weight": self.class_weight, "patience": self.patience,
            "random_state": self.random_state, "beta1": self.beta1,
            "beta2": self.beta2, "epsilon": self.epsilon}))
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            cfg = json.loads(str(data["config"].item()))
            cfg["layer_sizes"] = tuple(cfg["layer_sizes"])
            model = cls(**cfg)
            model.parameters = {k: data[k].copy() for k in data.files if k != "config"}
        return model
