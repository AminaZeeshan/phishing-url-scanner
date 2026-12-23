# Label fix for Members A and B

**Problem.** In PhiUSIIL, label 1 means legitimate and 0 means phishing. The UCI dataset page says so
(https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset). `handoff/manifest.json` shows
`invert_binary_labels: false` with `1 = malicious`, so the saved models learned the opposite.

**How to see it.** In the raw CSV, `https://www.southbankmosaics.com` has label 1, while
`https://ipfs.io/ipfs/...` phishing pages have label 0. In the saved logistic regression, using https is
the strongest sign of "malicious" (+1.79).

**Fix for Member A.** Add one flag to the last line of `run_member_a.ps1`:

```powershell
python .\src\prepare_data.py --input .\data\raw\PhiUSIIL_Phishing_URL_Dataset.csv --url-col URL --label-col label --invert-binary-labels --out-dir .\handoff
```

Keep `tldextract` uninstalled, or the features change.

**Fix for Member B.** Run `train_logistic.py`, `train_mlp.py` and `run_evaluation.py` again, then update the
numbers and error analysis in the report.

**Test results after the fix** (threshold chosen on validation at a false-positive rate of 5% or less):

| | LogReg | MLP |
|---|---|---|
| PR-AUC | 0.9942 | 0.9976 |
| ROC-AUC | 0.9931 | 0.9969 |
| Recall (phishing caught) | 0.9823 | 0.9927 |
| False-positive rate | 0.0511 | 0.0521 |
| Precision | 0.9341 | 0.9335 |
| F1 | 0.9576 | 0.9622 |
| Accuracy | 0.9631 | 0.9669 |
| Brier score | 0.0248 | 0.0044 |

These come from `model_bundle/bundle.json`. The earlier accuracy of 0.995 for the MLP measured how well it
recognised legitimate sites, so it cannot be compared directly.

**Suggested improvement.** Add safe links that have paths from a second public dataset. Every safe link in
PhiUSIIL is a home page, so these test scores are higher than real use would give.
