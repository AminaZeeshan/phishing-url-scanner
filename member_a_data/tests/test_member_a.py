"""Unit tests for Member A's offline data & feature-engineering pipeline.

Run with:
    pytest test_member_a.py
"""

import csv
import json
from pathlib import Path
import sys

import numpy as np

# Ensure local imports work whether pytest is run inside or outside member_a_data/.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from prepare_data import run_pipeline
from url_features import (
    FEATURE_NAMES,
    MAX_URL_LENGTH,
    canonicalize_url,
    extract_url_features,
    parse_domain_safe,
)


def _write_synthetic_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    """Create a small labeled CSV with an extra unused column to test exclusion."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "label", "html_title_unused"])
        writer.writerows(rows)


def _base_rows() -> list[tuple[str, str, str]]:
    """Return 24 rows across 12 distinct domains (multiple URLs per domain)."""
    return [
        # Benign domains (6 domains x 2 URLs each)
        ("https://example.com/home", "0", "Home"),
        ("https://sub.example.com/about", "0", "About"),
        ("https://uni.edu.pk/portal", "0", "Uni"),
        ("https://www.uni.edu.pk/courses", "0", "Courses"),
        ("https://docs.python.org/3/library/", "0", "Docs"),
        ("https://docs.python.org/3/tutorial/", "0", "Tutorial"),
        ("https://news.bbc.co.uk/world", "0", "BBC"),
        ("https://sport.bbc.co.uk/cricket", "0", "Sport"),
        ("https://github.com/numpy/numpy", "0", "GitHub"),
        ("https://github.com/pytest-dev/pytest", "0", "Pytest"),
        ("https://wikipedia.org/wiki/Python", "0", "Wiki"),
        ("https://en.wikipedia.org/wiki/Phishing", "0", "Wiki2"),
        # Malicious domains (6 domains x 2 URLs each)
        ("http://login-paypal.xyz/verify", "1", "Verify"),
        ("http://secure.login-paypal.xyz/update", "1", "Update"),
        ("http://192.168.10.5:8080/bank/login", "1", "IP"),
        ("http://192.168.10.5:8080/bank/confirm", "1", "IP2"),
        ("http://xn--pple-43d.com/signin?id=1", "1", "IDN"),
        ("http://account.xn--pple-43d.com/password", "1", "IDN2"),
        ("http://bit.ly/3AbCdEf", "1", "Short"),
        ("http://bit.ly/9ZyXwVu", "1", "Short2"),
        ("http://evil-auth.top/a//http://google.com", "1", "Redir"),
        ("http://evil-auth.top/support/billing", "1", "Billing"),
        ("http://google.com@fake-login.info/account", "1", "At"),
        ("http://fake-login.info/verify%20user", "1", "Enc"),
    ]


def test_zero_leakage_and_array_shapes(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    out_dir = tmp_path / "out"
    _write_synthetic_csv(csv_path, _base_rows())

    manifest = run_pipeline(
        input_csv=csv_path,
        url_col="url",
        label_col="label",
        out_dir=out_dir,
        seed=42,
    )

    leakage = json.loads((out_dir / "leakage_report.json").read_text(encoding="utf-8"))
    scaler = json.loads((out_dir / "scaler_params.json").read_text(encoding="utf-8"))

    # Grouped split must have zero domain and zero URL overlap.
    assert manifest["leakage_check_passed"] is True
    assert leakage["grouped_split"]["domain_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    assert leakage["grouped_split"]["canonical_url_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    # Confirm unused HTML column was excluded.
    assert "html_title_unused" in manifest["excluded_columns"]

    # Check shapes, exact feature_names alignment, and zero NaN/Inf.
    assert scaler["feature_names"] == FEATURE_NAMES
    assert len(scaler["mean"]) == len(FEATURE_NAMES)
    assert len(scaler["std"]) == len(FEATURE_NAMES)
    assert scaler["eps"] == 1e-8

    total_rows = 0
    for split in ("train", "val", "test"):
        X = np.load(out_dir / f"X_{split}.npy")
        y = np.load(out_dir / f"y_{split}.npy")
        assert X.ndim == 2
        assert X.shape[1] == len(FEATURE_NAMES)
        assert X.shape[0] == y.shape[0]
        assert np.isfinite(X).all(), f"{split} contains NaN or Inf"
        assert set(np.unique(y)).issubset({0, 1})
        total_rows += X.shape[0]

    assert total_rows == manifest["cleaning_stats"]["clean_row_count"]


def test_scaler_uses_train_only(tmp_path: Path) -> None:
    """Changing Val/Test feature values must NOT alter scaler_params.json."""
    rows_a = _base_rows()
    csv_a = tmp_path / "a.csv"
    out_a = tmp_path / "out_a"
    _write_synthetic_csv(csv_a, rows_a)
    run_pipeline(csv_a, "url", "label", out_a, seed=7)

    # First run leakage report tells us which domains landed in val/test,
    # so we build a second CSV modifying ONLY a URL from a test/val domain.
    from prepare_data import deduplicate_and_extract, domain_aware_split

    recs, _ = deduplicate_and_extract(csv_a, "url", "label")
    splits = domain_aware_split(recs, seed=7)
    train_domains = {r["etld1"] for r in splits["train"]}

    rows_b = []
    changed_non_train = False
    for url, label, title in rows_a:
        dom = parse_domain_safe(url)["etld1"]
        if dom not in train_domains and not changed_non_train:
            # Make this non-train URL dramatically longer with many digits and hyphens.
            url = url + "/" + ("999-login-verify-" * 20)
            changed_non_train = True
        rows_b.append((url, label, title))

    assert changed_non_train, "Expected at least one non-train row to modify"

    csv_b = tmp_path / "b.csv"
    out_b = tmp_path / "out_b"
    _write_synthetic_csv(csv_b, rows_b)
    run_pipeline(csv_b, "url", "label", out_b, seed=7)

    scaler_a = json.loads((out_a / "scaler_params.json").read_text(encoding="utf-8"))
    scaler_b = json.loads((out_b / "scaler_params.json").read_text(encoding="utf-8"))

    # Train mean/std must match bit-for-bit even though a Val/Test URL changed drastically.
    assert np.allclose(scaler_a["mean"], scaler_b["mean"], atol=0.0, rtol=0.0)
    assert np.allclose(scaler_a["std"], scaler_b["std"], atol=0.0, rtol=0.0)


def test_edge_cases_url_features() -> None:
    # 1. Empty / whitespace URL
    assert extract_url_features("")["status"] == "invalid"
    assert extract_url_features("   \t  ")["status"] == "invalid"

    # 2. Missing http:// scheme (bare domain)
    bare = extract_url_features("Login-Bank.xyz/account/verify")
    assert bare["status"] == "ok"
    assert bare["features"]["had_scheme"] == 0.0
    assert bare["features"]["is_https"] == 0.0
    assert bare["features"]["upper_ratio"] > 0.0  # Preserved before lowercasing!
    assert "scheme_assumed_http" in bare["warnings"]
    assert bare["etld1"] == "login-bank.xyz"

    # 3. IPv4 literal URL with non-standard port
    ip_res = extract_url_features("http://192.168.1.10:8080/login")
    assert ip_res["status"] == "ok"
    assert ip_res["features"]["is_ip_literal"] == 1.0
    assert ip_res["features"]["has_non_standard_port"] == 1.0
    assert ip_res["features"]["subdomain_count"] == 0.0
    assert ip_res["etld1"] == "192.168.1.10"

    # 4. Punycode xn-- domain
    idn_res = extract_url_features("https://xn--pple-43d.com/signin")
    assert idn_res["status"] == "ok"
    assert idn_res["features"]["has_punycode_or_non_ascii"] == 1.0
    assert idn_res["features"]["is_https"] == 1.0

    # 5. Non-HTTP(S) schemes rejected as unsupported_scheme
    js_res = extract_url_features("javascript:alert(1)")
    assert js_res["status"] == "unsupported_scheme"
    mail_res = extract_url_features("mailto:admin@example.com")
    assert mail_res["status"] == "unsupported_scheme"

    # 6. Very long URL handled safely without crashing; true raw_length preserved
    long_url = "https://example.com/" + ("a" * (MAX_URL_LENGTH + 500))
    long_res = extract_url_features(long_url)
    assert long_res["status"] == "ok"
    assert long_res["features"]["raw_length"] == float(len(long_url))
    assert "very_long_url_truncated_for_parsing" in long_res["warnings"]

    # 7. Multi-part suffix offline parser (e.g., co.uk / edu.pk)
    assert parse_domain_safe("https://news.bbc.co.uk/world")["etld1"] == "bbc.co.uk"
    assert parse_domain_safe("https://portal.uet.edu.pk/login")["etld1"] == "uet.edu.pk"

    # 8. '@' userinfo trick extracts real host (evil.com) and sets flag
    at_res = extract_url_features("https://google.com@evil.com/login")
    assert at_res["status"] == "ok"
    assert at_res["etld1"] == "evil.com"
    assert at_res["features"]["has_at_symbol"] == 1.0

    # 9. Canonical URL removes default port and fragment
    assert canonicalize_url("HTTP://Example.COM:80/#top") == "http://example.com"


def test_conflicting_duplicate_labels_dropped(tmp_path: Path) -> None:
    rows = _base_rows() + [
        # Same canonical URL with conflicting labels (0 and 1) -> BOTH must be dropped.
        ("http://conflict-site.com/page", "0", "Good?"),
        ("HTTP://CONFLICT-SITE.COM:80/page#frag", "1", "Bad?"),
        # Exact same canonical URL with SAME label -> deduplicated to 1 copy.
        ("https://example.com/home#section", "0", "Dup"),
        # Edge-case rows inside CSV should be skipped cleanly without crashing.
        ("javascript:alert(1)", "1", "JS"),
        ("   ", "0", "Empty"),
    ]
    csv_path = tmp_path / "conflicts.csv"
    out_dir = tmp_path / "out"
    _write_synthetic_csv(csv_path, rows)

    manifest = run_pipeline(csv_path, "url", "label", out_dir, seed=42)
    stats = manifest["cleaning_stats"]

    assert stats["conflicting_duplicate_urls_dropped"] == 1
    assert stats["conflicting_rows_dropped"] == 2
    assert "http://conflict-site.com/page" in stats["conflicting_url_samples"]
    assert stats["exact_duplicates_removed"] == 1
    assert stats["skipped_unsupported_scheme"] == 1
    assert stats["skipped_invalid_url"] == 1
    assert stats["clean_row_count"] == 24
