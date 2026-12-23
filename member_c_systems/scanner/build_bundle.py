"""Build the frozen model bundle used by the app (Contract 2: B -> C).

    python -m scanner.build_bundle          (run inside member_c_systems/)

Why this exists: in PhiUSIIL, label 1 means LEGITIMATE and 0 means PHISHING. The
current member_a_data/handoff was built without --invert-binary-labels, so models
trained on it output the probability of being SAFE while calling it "malicious".
This script re-runs Member A's pipeline with the flag ON, then trains Member B's
own classes with Member B's own hyper-parameters. Their folders are not touched.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np

from . import teammates as tm
from member_b_models.evaluation.metrics import binary_metrics
from member_b_models.evaluation.threshold_tuning import (
    risk_tier_thresholds, select_threshold_at_max_fpr,
)
from prepare_data import run_pipeline

RAW_CSV = tm.PROJECT_ROOT / "member_a_data/data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
BUNDLE_DIR = tm.MEMBER_C_DIR / "model_bundle"


def build(raw_csv: Path = RAW_CSV, out_dir: Path = BUNDLE_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        manifest = run_pipeline(raw_csv, "URL", "label", tmp, seed=42,
                                invert_binary_labels=True)
        scaler = json.loads((tmp / "scaler_params.json").read_text(encoding="utf-8"))
        data = {n: np.load(tmp / f"{n}.npy") for n in
                ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}

    y = data["y_train"]
    class_weight = {0: 1.0, 1: float(np.sum(y == 0) / np.sum(y == 1))}
    models = {
        # Same settings as member_b_models/training/*.py
        "logreg_v1": tm.LogisticRegression(learning_rate=0.05, epochs=1000, l2=0.01,
                                           class_weight=class_weight),
        "mlp_v1": tm.MLP(layer_sizes=(len(scaler["feature_names"]), 64, 32, 1),
                         learning_rate=0.001, epochs=100, batch_size=256, l2=1e-4,
                         class_weight=class_weight, patience=10, random_state=42),
    }
    info = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": manifest["sha256"],
        "label_mapping": {"0": "benign", "1": "malicious"},
        "invert_binary_labels": True,
        "split_sizes": manifest["split_sizes"],
        "leakage_check_passed": manifest["leakage_check_passed"],
        "scaler": scaler,
        "models": {},
    }
    for name, model in models.items():
        print(f"training {name} ...", flush=True)
        model.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
        model.save(out_dir / f"{name}.npz")
        val_scores = model.predict_proba(data["X_val"])
        decision = select_threshold_at_max_fpr(data["y_val"], val_scores, 0.05)
        tiers = risk_tier_thresholds(data["y_val"], val_scores)
        test = binary_metrics(data["y_test"], model.predict_proba(data["X_test"]),
                              decision["threshold"])
        info["models"][name] = {"validation_threshold": decision, "risk_tiers": tiers,
                                "test_metrics": test}
        print(json.dumps(info["models"][name], indent=1), flush=True)
    (out_dir / "bundle.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    build()
