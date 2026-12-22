"""Train the from-scratch NumPy MLP using prepared arrays."""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from member_b_models.models.neural_network import MLP
from member_b_models.evaluation.metrics import binary_metrics
from member_b_models.evaluation.threshold_tuning import select_threshold_at_max_fpr


def main():
    handoff = ROOT/"member_a_data"/"handoff"
    X_train, y_train = np.load(handoff/"X_train.npy"), np.load(handoff/"y_train.npy")
    X_val, y_val = np.load(handoff/"X_val.npy"), np.load(handoff/"y_val.npy")
    X_test, y_test = np.load(handoff/"X_test.npy"), np.load(handoff/"y_test.npy")
    positive_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
    model = MLP(layer_sizes=(X_train.shape[1], 64, 32, 1), learning_rate=0.001,
                epochs=100, batch_size=256, l2=1e-4,
                class_weight={0: 1.0, 1: positive_weight}, patience=10, random_state=42)
    model.fit(X_train, y_train, X_val, y_val)
    selected = select_threshold_at_max_fpr(y_val, model.predict_proba(X_val), max_fpr=0.05)
    metrics = binary_metrics(y_test, model.predict_proba(X_test), selected["threshold"])
    out = ROOT/"member_b_models"/"artifacts"/"mlp"/"model.npz"
    model.save(out)
    result_path = ROOT/"member_b_models"/"results"/"metrics"/"mlp.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps({"validation_threshold": selected, "test_metrics": metrics}, indent=2))
    print("Validation threshold:", selected)
    print("Held-out test metrics:", metrics)
    print("Saved model:", out)


if __name__ == "__main__":
    main()
