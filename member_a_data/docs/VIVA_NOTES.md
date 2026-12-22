# Member A — Viva Cheat Sheet (1-Page)

**What I own:** Raw dataset checks, URL cleaning, offline feature extraction (`url_features.py`), domain-aware splitting, Train-only scaling (`prepare_data.py`), and data/leakage tests (`test_member_a.py`).

## 1. Key Design Choices (and Why)
- **Raw URL clues saved before normalizing:** `raw_length`, `had_scheme`, and `upper_ratio` are measured *before* adding `http://` or lowercasing so we do not erase phishing clues.
- **28 offline lexical/structural/entropy features:** Lengths, depth, counts/ratios, Shannon entropy (measures text randomness in bits/char), IP literal (`ipaddress`, no DNS), non-standard port, `@` trick, `//` redirect, embedded `http://`, punycode (`xn--` / non-ASCII), `%XX` encoding, shortener flag, and 15 fixed phishing words.
- **100% offline parsing:** If `tldextract` is installed, we pass `suffix_list_urls=()` so it never hits the internet. If missing or empty, a built-in suffix table handles domains like `.co.uk` and `.edu.pk`.
- **Single shared module:** Member C imports `extract_url_features()` and `parse_domain_safe()` directly so live scans compute the exact same features as training.
- **Exact duplicate & conflict handling:** Canonicalize only for dedup (lowercase scheme/host, strip `:80`/`:443`, `#fragment`, trailing root `/`). Same URL + same label keeps 1 copy. Same URL + conflicting labels (`0` and `1`) drops **both** instead of guessing.
- **Dataset integrity:** SHA-256 hash, row counts, class counts, and excluded columns are saved in `manifest.json`. Extra CSV columns (like scraped HTML/WHOIS) are dropped because a single pasted URL cannot supply them offline.

## 2. Exact Viva Answers

**Q: What is domain leakage, and how did you prevent it?**
> If `http://paypal-login.xyz/1` is in Train and `http://paypal-login.xyz/2` is in Test, the model just memorizes the domain name and gets fake-high accuracy (98–99%). We group URLs by their registrable domain (`eTLD+1`) and assign each whole domain to only one split (70/15/15). `leakage_report.json` proves `0` overlapping domains for our grouped split and compares it against a naive random split.

**Q: Why fit the scaler on Train only?**
> Computing `mean` and `std` on the full dataset leaks information about Val/Test distributions into training. We call `fit_scaler(X_train)` and reuse those saved Train stats on Val, Test, and live scans. Constant Train features (`std < 1e-8`) divide by `1.0` instead of `eps` so unseen non-zero test values do not explode to `1e8`.

**Q: Why do URL-only features have limits?**
> They cannot detect hacked legitimate websites (clean URL, malicious HTML), hidden destinations behind URL shorteners (`bit.ly`), or brand-new clean-looking phishing domains. Long harmless tracking links can also trigger false positives. That is why we present this as a **triage prototype** with an uncertain risk tier, not enterprise security.

**Q: How do you handle class imbalance?**
> In `prepare_data.py`, our grouped split allocates benign and malicious domain buckets separately so all three splits keep a similar class ratio, and we log exact per-split class counts in `manifest.json`. We do **not** oversample before splitting (that would cause leakage). Member B handles remaining imbalance with class-weighted loss, PR-AUC, and Recall at FPR ≤ 5%.

**Q: What about dataset label conventions (like PhiUSIIL)?**
> Some datasets use `1 = legitimate, 0 = phishing`, which is opposite to our standard (`0 = benign, 1 = malicious`). We include an explicit `--invert-binary-labels` flag and log `label_mapping` in `manifest.json` so we never accidentally flip labels.

## 3. Handoff Files for Member B & Member C
- **Member B loads:** `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`, `manifest.json`, `leakage_report.json`.
- **Member C loads/imports:** `url_features.py` (`extract_url_features`, `parse_domain_safe`, `FEATURE_NAMES`) + `scaler_params.json`.
