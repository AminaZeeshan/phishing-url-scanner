# Member B — Models

This folder contains NumPy-only implementations for the phishing URL classifier.

## Inputs
Run the scripts from the repository root. They read the prepared arrays from:
`member_a_data/handoff/{X_train,y_train,X_val,y_val,X_test,y_test}.npy`.

The arrays contain 28 already-standardized features. **Do not scale them a second time.** Labels are 0 = benign and 1 = malicious.

## Train
```bash
python member_b_models/training/train_logistic.py
python member_b_models/training/train_mlp.py
```

Each script selects a threshold on validation data to maximize recall subject to FPR <= 5%, then evaluates the frozen threshold on the held-out test set. Trained bundles are saved locally under `member_b_models/artifacts/`; metric JSON files are saved under `member_b_models/results/metrics/`.

## Tests
```bash
python -m pytest member_b_models/tests -q
```

The tests cover finite-difference gradient checks, tiny-batch overfitting, deterministic training, and save/load prediction parity.

## Model boundary
The classifier uses offline URL-string features only. It does not fetch URLs, DNS, page content, redirects, WHOIS or remote reputation. Any RAG explanation component is separate and must not modify the model's probability or verdict.
