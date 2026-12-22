"""Train NumPy logistic regression from Member A's prepared arrays."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from member_b_models.models.logistic_regression import LogisticRegression
from member_b_models.evaluation.metrics import binary_metrics
from member_b_models.evaluation.threshold_tuning import select_threshold_at_max_fpr


def main():
    handoff = ROOT / "member_a_data" / "handoff"
    X_train, y_train = np.load(handoff/"X_train.npy"), np.load(handoff/"y_train.npy")
    X_val, y_val = np.load(handoff/"X_val.npy"), np.load(handoff/"y_val.npy")
    X_test, y_test = np.load(handoff/"X_test.npy"), np.load(handoff/"y_test.npy")
    model = LogisticRegression(learning_rate=0.05, epochs=1000, l2=0.01,
                               class_weight={0: 1.0, 1: len(y_train[y_train==0])/len(y_train[y_train==1])})
    model.fit(X_train, y_train, X_val, y_val)
    val_scores = model.predict_proba(X_val)
    selected = select_threshold_at_max_fpr(y_val, val_scores, max_fpr=0.05)
    test_scores = model.predict_proba(X_test)
    metrics = binary_metrics(y_test, test_scores, selected["threshold"])
    out = ROOT/"member_b_models"/"artifacts"/"logistic_regression"/"model.npz"
    model.save(out)
    result_path = ROOT/"member_b_models"/"results"/"metrics"/"logistic_regression.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    result_path.write_text(json.dumps({"validation_threshold": selected, "test_metrics": metrics}, indent=2))
    print("Validation threshold:", selected)
    print("Held-out test metrics:", metrics)
    print("Saved model:", out)


if __name__ == "__main__":
    main()
