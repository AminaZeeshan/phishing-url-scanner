# Member B — Models

This folder contains NumPy-only implementations for the phishing URL classifier.

## Inputs
Run scripts from the repository root. They read prepared arrays from:
`member_a_data/handoff/{X_train,y_train,X_val,y_val,X_test,y_test}.npy`.

The arrays contain 28 already-standardized features. **Do not scale them a second time.** Labels are 0 = benign and 1 = malicious.

## Train
```bash
python member_b_models/training/train_logistic.py
python member_b_models/training/train_mlp.py
```

Each script selects a threshold on validation data to maximize recall subject to FPR <= 5%, then evaluates the frozen threshold on the held-out test set. Trained bundles are saved locally under `member_b_models/artifacts/`; metric JSON files are saved under `member_b_models/results/metrics/`.

## Post-training analysis
After both model artifacts have been trained locally, run:
```bash
python member_b_models/evaluation/run_evaluation.py
```

This reports validation-derived low/medium/high risk boundaries, global mean-absolute logit feature contributions, and test false-positive/false-negative examples with feature-level evidence. Analysis JSON files are written to `member_b_models/results/analysis/`.

Feature contributions are local first-order explanations relative to the zero baseline in standardized feature space. They are **not causal explanations or SHAP values**. The prepared handoff arrays do not contain raw URL strings, so error reports identify rows by test-set index and feature values rather than printing URLs.

Risk tiers are operating-policy bands derived from validation FPR constraints (5% and 1%); they are not calibrated probability categories. The test set is used only to report final errors and feature importance, never to tune thresholds.

## Tests
```bash
python -m pytest member_b_models/tests -q
```

The tests cover finite-difference gradient checks, tiny-batch overfitting, deterministic training, save/load prediction parity, risk-tier constraints, and attribution utilities.

## Model boundary
The classifier uses offline URL-string features only. It does not fetch URLs, DNS, page content, redirects, WHOIS or remote reputation. Any RAG explanation component is separate and must not modify the model's probability or verdict.
