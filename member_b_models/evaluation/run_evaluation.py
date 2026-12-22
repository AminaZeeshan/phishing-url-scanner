"""Run post-training attribution, risk-tier and error analysis for both models."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from member_b_models.models.logistic_regression import LogisticRegression
from member_b_models.models.neural_network import MLP
from member_b_models.evaluation.feature_attribution import global_feature_importance
from member_b_models.evaluation.error_analysis import error_summary
from member_b_models.evaluation.threshold_tuning import risk_tier_thresholds


def main():
    handoff = ROOT / "member_a_data" / "handoff"
    X_val = np.load(handoff / "X_val.npy")
    y_val = np.load(handoff / "y_val.npy")
    X_test = np.load(handoff / "X_test.npy")
    y_test = np.load(handoff / "y_test.npy")
    manifest = json.loads((handoff / "manifest.json").read_text())
    feature_names = manifest["feature_names"]

    model_specs = {
        "logistic_regression": (LogisticRegression, "member_b_models/artifacts/logistic_regression/model.npz"),
        "mlp": (MLP, "member_b_models/artifacts/mlp/model.npz"),
    }
    output_dir = ROOT / "member_b_models" / "results" / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, (model_class, artifact_path) in model_specs.items():
        model = model_class.load(ROOT / artifact_path)
        validation_scores = model.predict_proba(X_val)
        test_scores = model.predict_proba(X_test)
        metrics_path = ROOT / "member_b_models" / "results" / "metrics" / f"{name}.json"
        metrics = json.loads(metrics_path.read_text())
        threshold = metrics["validation_threshold"]["threshold"]

        result = {
            "model": name,
            "threshold_used_for_test_errors": threshold,
            "risk_tiers": risk_tier_thresholds(y_val, validation_scores),
            "global_feature_importance": global_feature_importance(
                model, X_test, feature_names
            ),
            "test_error_analysis": error_summary(
                y_test, test_scores, threshold=threshold, limit=25,
                X=X_test, feature_names=feature_names, model=model
            ),
            "limitations": [
                "Feature contributions are first-order local logit attributions, not causal explanations or SHAP.",
                "Error records contain feature vectors and row indices; raw URLs are not present in the handoff arrays.",
                "Risk tiers are operating-policy bands derived from validation FPR constraints, not calibrated probability categories."
            ]
        }
        path = output_dir / f"{name}.json"
        path.write_text(json.dumps(result, indent=2))
        print(f"\n{name}")
        print("Risk tiers:", result["risk_tiers"])
        print("Top 5 features:", result["global_feature_importance"][:5])
        print("Test FP/FN:",
              result["test_error_analysis"]["false_positive_count"],
              result["test_error_analysis"]["false_negative_count"])
        print("Saved analysis:", path)


if __name__ == "__main__":
    main()
