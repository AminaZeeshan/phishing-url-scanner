"""Prepare a leakage-free dataset for the Phishing & Malicious URL Scanner (Member A).

Example usage:
    python prepare_data.py --input urls.csv --url-col url --label-col label --out-dir out_data --seed 42
    python prepare_data.py --input phiussiil.csv --url-col URL --label-col label --invert-binary-labels --out-dir out_data
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from url_features import FEATURE_NAMES, extract_url_features, feature_vector

EPS_DEFAULT = 1e-8
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

BENIGN_LABELS = {"0", "benign", "legitimate", "legit", "safe", "good", "clean", "ham"}
MALICIOUS_LABELS = {
    "1",
    "phishing",
    "phish",
    "malicious",
    "malware",
    "defacement",
    "bad",
    "spam",
    "suspicious",
}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a raw dataset file so experiments are reproducible."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_binary_label(raw_label: str, invert_binary: bool = False) -> int | None:
    """Map raw string labels to 0 (benign) or 1 (malicious).

    Returns None for missing or unrecognized labels.
    Use invert_binary=True for datasets like PhiUSIIL where 1=legitimate, 0=phishing.
    """
    if raw_label is None:
        return None
    text = str(raw_label).strip().lower()
    # Handle floats like '0.0' or '1.0' from CSV exports.
    if text == "0.0":
        text = "0"
    elif text == "1.0":
        text = "1"

    if text in BENIGN_LABELS:
        value = 0
    elif text in MALICIOUS_LABELS:
        value = 1
    else:
        return None

    return (1 - value) if invert_binary else value


def deduplicate_and_extract(
    csv_path: Path,
    url_col: str,
    label_col: str,
    max_rows: int | None = None,
    invert_binary: bool = False,
) -> tuple[list[dict], dict]:
    """Read CSV, extract offline URL features, deduplicate, and drop label conflicts.

    Any canonical URL that appears with BOTH label 0 and label 1 is dropped entirely
    instead of guessing, so noisy contradictions cannot poison training or evaluation.
    """
    raw_row_count = 0
    raw_class_counts = Counter()
    skipped_invalid_url = 0
    skipped_unsupported_scheme = 0
    skipped_bad_label = 0
    excluded_columns = []

    # Group extracted rows by canonical URL to spot exact duplicates and conflicts.
    by_canonical = defaultdict(list)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {csv_path}")
        if url_col not in reader.fieldnames:
            raise ValueError(
                f"URL column '{url_col}' not found. Available columns: {reader.fieldnames}"
            )
        if label_col not in reader.fieldnames:
            raise ValueError(
                f"Label column '{label_col}' not found. Available columns: {reader.fieldnames}"
            )

        # Any other CSV column (e.g., scraped HTML/WHOIS columns) is intentionally excluded
        # because a single pasted URL cannot provide page content offline.
        excluded_columns = [
            col for col in reader.fieldnames if col not in (url_col, label_col)
        ]

        for row in reader:
            if max_rows is not None and raw_row_count >= max_rows:
                break
            raw_row_count += 1

            raw_url = row.get(url_col, "")
            raw_label = row.get(label_col, "")
            raw_class_counts[str(raw_label).strip()] += 1

            label = parse_binary_label(raw_label, invert_binary=invert_binary)
            if label is None:
                skipped_bad_label += 1
                continue

            result = extract_url_features(raw_url)
            if result["status"] == "unsupported_scheme":
                skipped_unsupported_scheme += 1
                continue
            if result["status"] != "ok":
                skipped_invalid_url += 1
                continue

            by_canonical[result["canonical_url"]].append(
                {
                    "canonical_url": result["canonical_url"],
                    "etld1": result["etld1"],
                    "label": label,
                    "features": feature_vector(result["features"]),
                }
            )

    clean_records = []
    exact_duplicates_removed = 0
    conflicting_urls_dropped = 0
    conflicting_rows_dropped = 0
    conflicting_samples = []

    for canon_url in sorted(by_canonical.keys()):
        group = by_canonical[canon_url]
        labels_seen = {item["label"] for item in group}

        if len(labels_seen) > 1:
            # Drop all copies of conflicting URLs instead of silently picking one.
            conflicting_urls_dropped += 1
            conflicting_rows_dropped += len(group)
            if len(conflicting_samples) < 10:
                conflicting_samples.append(canon_url)
            continue

        # Keep the first row for identical URLs sharing the same label.
        clean_records.append(group[0])
        exact_duplicates_removed += len(group) - 1

    clean_class_counts = Counter(r["label"] for r in clean_records)

    stats = {
        "raw_row_count": raw_row_count,
        "raw_class_counts": dict(sorted(raw_class_counts.items())),
        "excluded_columns": excluded_columns,
        "skipped_bad_label": skipped_bad_label,
        "skipped_invalid_url": skipped_invalid_url,
        "skipped_unsupported_scheme": skipped_unsupported_scheme,
        "exact_duplicates_removed": exact_duplicates_removed,
        "conflicting_duplicate_urls_dropped": conflicting_urls_dropped,
        "conflicting_rows_dropped": conflicting_rows_dropped,
        "conflicting_url_samples": conflicting_samples,
        "clean_row_count": len(clean_records),
        "clean_class_counts": {
            str(k): int(v) for k, v in sorted(clean_class_counts.items())
        },
        "unique_domains": len({r["etld1"] for r in clean_records}),
    }
    return clean_records, stats


def domain_aware_split(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """Split records 70/15/15 grouped by eTLD+1 domain.

    All URLs from the same registrable domain stay in the exact same split so the
    model cannot memorize a domain name from Train and score easy points on Val/Test.
    """
    by_domain = defaultdict(list)
    for rec in records:
        by_domain[rec["etld1"]].append(rec)

    if len(by_domain) < 3:
        raise ValueError(
            f"Need at least 3 distinct eTLD+1 domains for 70/15/15 split, found {len(by_domain)}."
        )

    rng = random.Random(seed)
    domain_items = list(by_domain.items())
    # Shuffle first for random tie-breaking, then group by majority class for balance.
    rng.shuffle(domain_items)

    class_0_domains = []
    class_1_domains = []
    for domain, rows in domain_items:
        pos_count = sum(r["label"] for r in rows)
        if pos_count >= len(rows) / 2:
            class_1_domains.append((domain, rows))
        else:
            class_0_domains.append((domain, rows))

    # Place larger domains first within each class so greedy fill stays balanced.
    class_0_domains.sort(key=lambda item: len(item[1]), reverse=True)
    class_1_domains.sort(key=lambda item: len(item[1]), reverse=True)

    splits = {"train": [], "val": [], "test": []}
    split_domains = {"train": set(), "val": set(), "test": set()}

    for bucket in (class_0_domains, class_1_domains):
        bucket_total = sum(len(rows) for _, rows in bucket)
        if bucket_total == 0:
            continue
        targets = {name: bucket_total * ratio for name, ratio in SPLIT_RATIOS.items()}
        current = {"train": 0, "val": 0, "test": 0}

        for domain, rows in bucket:
            # Pick whichever split is furthest below its target row count.
            chosen = max(
                ("train", "val", "test"),
                key=lambda name: targets[name] - current[name],
            )
            splits[chosen].extend(rows)
            split_domains[chosen].add(domain)
            current[chosen] += len(rows)

    # Safety fallback: if one very large domain starved val/test, move one small domain over.
    for target_split in ("val", "test", "train"):
        if len(split_domains[target_split]) == 0:
            donor = max(("train", "val", "test"), key=lambda s: len(split_domains[s]))
            donor_domain = min(
                split_domains[donor], key=lambda d: len(by_domain[d])
            )
            moved = [r for r in splits[donor] if r["etld1"] == donor_domain]
            splits[donor] = [r for r in splits[donor] if r["etld1"] != donor_domain]
            splits[target_split].extend(moved)
            split_domains[donor].remove(donor_domain)
            split_domains[target_split].add(donor_domain)

    # Deterministic final shuffle inside each split.
    for name in ("train", "val", "test"):
        rng.shuffle(splits[name])

    return splits


def random_row_split(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """Naive row-level 70/15/15 split used ONLY to measure domain leakage."""
    shuffled = list(records)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(round(n * SPLIT_RATIOS["train"]))
    val_end = train_end + int(round(n * SPLIT_RATIOS["val"]))
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def compute_leakage_stats(splits: dict[str, list[dict]]) -> dict:
    """Measure domain and canonical-URL overlaps across Train/Val/Test."""
    domains = {name: {r["etld1"] for r in rows} for name, rows in splits.items()}
    urls = {name: {r["canonical_url"] for r in rows} for name, rows in splits.items()}

    train_val_dom = len(domains["train"] & domains["val"])
    train_test_dom = len(domains["train"] & domains["test"])
    val_test_dom = len(domains["val"] & domains["test"])

    train_val_url = len(urls["train"] & urls["val"])
    train_test_url = len(urls["train"] & urls["test"])
    val_test_url = len(urls["val"] & urls["test"])

    val_rows_in_train_dom = sum(
        1 for r in splits["val"] if r["etld1"] in domains["train"]
    )
    test_rows_in_train_dom = sum(
        1 for r in splits["test"] if r["etld1"] in domains["train"]
    )

    val_len = max(len(splits["val"]), 1)
    test_len = max(len(splits["test"]), 1)

    return {
        "unique_domains_per_split": {k: len(v) for k, v in domains.items()},
        "domain_overlap": {
            "train_val": train_val_dom,
            "train_test": train_test_dom,
            "val_test": val_test_dom,
        },
        "canonical_url_overlap": {
            "train_val": train_val_url,
            "train_test": train_test_url,
            "val_test": val_test_url,
        },
        "val_rows_sharing_train_domain": val_rows_in_train_dom,
        "val_pct_sharing_train_domain": round(100.0 * val_rows_in_train_dom / val_len, 2),
        "test_rows_sharing_train_domain": test_rows_in_train_dom,
        "test_pct_sharing_train_domain": round(100.0 * test_rows_in_train_dom / test_len, 2),
        "zero_domain_leakage": (
            train_val_dom == 0 and train_test_dom == 0 and val_test_dom == 0
        ),
        "zero_url_leakage": (
            train_val_url == 0 and train_test_url == 0 and val_test_url == 0
        ),
    }


def fit_scaler(X_train: np.ndarray, eps: float = EPS_DEFAULT) -> dict:
    """Compute standardization parameters strictly from X_train.

    Fitting mean/std on the full dataset would leak Val/Test distribution info into Train.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    return {
        "feature_names": list(FEATURE_NAMES),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "eps": float(eps),
        "formula": "(x - mean) / (std if std >= eps else 1.0)",
    }


def apply_scaler(X: np.ndarray, scaler_params: dict) -> np.ndarray:
    """Apply saved Train scaler parameters to any feature matrix (Train, Val, Test).

    Constant features (std < eps) are divided by 1.0 instead of eps so unseen
    non-zero values at inference time do not explode to ~1e8.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    mean = np.asarray(scaler_params["mean"], dtype=np.float64)
    std = np.asarray(scaler_params["std"], dtype=np.float64)
    eps = float(scaler_params["eps"])
    denom = np.where(std < eps, 1.0, std)
    return (X_arr - mean) / denom


def records_to_arrays(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Convert cleaned record dicts into (X float64, y int64) NumPy arrays."""
    if not records:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64), np.empty((0,), dtype=np.int64)
    X = np.asarray([r["features"] for r in records], dtype=np.float64)
    y = np.asarray([r["label"] for r in records], dtype=np.int64)
    return X, y


def validate_outputs(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    grouped_leakage: dict,
) -> None:
    """Fail loudly if arrays contain NaN/Inf, wrong column count, or any leakage."""
    for name, arr in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"{name} has shape {arr.shape}, expected (*, {len(FEATURE_NAMES)})"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains NaN or Inf values!")

    if not grouped_leakage["zero_domain_leakage"]:
        raise ValueError(
            f"Domain leakage detected in grouped split: {grouped_leakage['domain_overlap']}"
        )
    if not grouped_leakage["zero_url_leakage"]:
        raise ValueError(
            f"URL leakage detected in grouped split: {grouped_leakage['canonical_url_overlap']}"
        )


def run_pipeline(
    input_csv: Path,
    url_col: str,
    label_col: str,
    out_dir: Path,
    max_rows: int | None = None,
    seed: int = 42,
    invert_binary_labels: bool = False,
) -> dict:
    """Execute the full Member A data preparation pipeline and write handoff files."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    out_dir.mkdir(parents=True, exist_ok=True)
    sha256 = compute_sha256(input_csv)

    records, stats = deduplicate_and_extract(
        csv_path=input_csv,
        url_col=url_col,
        label_col=label_col,
        max_rows=max_rows,
        invert_binary=invert_binary_labels,
    )

    if len(records) < 3:
        raise ValueError(f"Too few valid rows after cleaning: {len(records)}")

    # 1. Leakage-free domain-aware split (used for actual model training & eval).
    grouped_splits = domain_aware_split(records, seed=seed)
    grouped_leakage = compute_leakage_stats(grouped_splits)

    # 2. Naive random split (ONLY to measure and report domain leakage for the viva).
    random_splits = random_row_split(records, seed=seed)
    random_leakage = compute_leakage_stats(random_splits)

    # 3. Build matrices and fit scaler strictly on Train.
    X_train_raw, y_train = records_to_arrays(grouped_splits["train"])
    X_val_raw, y_val = records_to_arrays(grouped_splits["val"])
    X_test_raw, y_test = records_to_arrays(grouped_splits["test"])

    scaler_params = fit_scaler(X_train_raw, eps=EPS_DEFAULT)
    X_train = apply_scaler(X_train_raw, scaler_params)
    X_val = apply_scaler(X_val_raw, scaler_params)
    X_test = apply_scaler(X_test_raw, scaler_params)

    validate_outputs(X_train, X_val, X_test, grouped_leakage)

    # 4. Save NumPy arrays and JSON metadata for Member B & Member C.
    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_test.npy", y_test)

    with (out_dir / "scaler_params.json").open("w", encoding="utf-8") as f:
        json.dump(scaler_params, f, indent=2)

    leakage_report = {
        "seed": seed,
        "split_ratios": SPLIT_RATIOS,
        "grouped_split": grouped_leakage,
        "random_split_comparison": random_leakage,
        "note": (
            "Random row splitting lets the same eTLD+1 domain appear in Train and Test, "
            "which inflates accuracy via domain memorization. Grouped splitting prevents this."
        ),
    }
    with (out_dir / "leakage_report.json").open("w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2)

    split_sizes = {
        "train": int(len(y_train)),
        "val": int(len(y_val)),
        "test": int(len(y_test)),
    }
    split_class_counts = {
        "train": {"0": int(np.sum(y_train == 0)), "1": int(np.sum(y_train == 1))},
        "val": {"0": int(np.sum(y_val == 0)), "1": int(np.sum(y_val == 1))},
        "test": {"0": int(np.sum(y_test == 0)), "1": int(np.sum(y_test == 1))},
    }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(input_csv),
        "sha256": sha256,
        "seed": seed,
        "max_rows": max_rows,
        "url_col": url_col,
        "label_col": label_col,
        "invert_binary_labels": invert_binary_labels,
        "label_mapping": {"0": "benign", "1": "malicious"},
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "split_sizes": split_sizes,
        "split_class_counts": split_class_counts,
        "leakage_check_passed": (
            grouped_leakage["zero_domain_leakage"]
            and grouped_leakage["zero_url_leakage"]
        ),
        "excluded_columns": stats["excluded_columns"],
        "excluded_columns_note": (
            "All columns other than url_col and label_col are excluded from features "
            "because scraped HTML/WHOIS/content data is unavailable when scanning a single "
            "raw URL offline."
        ),
        "cleaning_stats": {
            k: v for k, v in stats.items() if k != "excluded_columns"
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Prepared dataset written to: {out_dir}")
    print(f"  Raw rows: {stats['raw_row_count']} | Clean rows: {stats['clean_row_count']}")
    print(
        f"  Splits -> train: {split_sizes['train']}, val: {split_sizes['val']}, test: {split_sizes['test']}"
    )
    print(
        f"  Conflicting URLs dropped: {stats['conflicting_duplicate_urls_dropped']} "
        f"| Exact duplicates removed: {stats['exact_duplicates_removed']}"
    )
    print(
        f"  Grouped domain overlap (T/V, T/Te, V/Te): "
        f"{grouped_leakage['domain_overlap']['train_val']}, "
        f"{grouped_leakage['domain_overlap']['train_test']}, "
        f"{grouped_leakage['domain_overlap']['val_test']}"
    )
    print(
        f"  Random  domain overlap (T/V, T/Te, V/Te): "
        f"{random_leakage['domain_overlap']['train_val']}, "
        f"{random_leakage['domain_overlap']['train_test']}, "
        f"{random_leakage['domain_overlap']['val_test']}"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Member A offline data preparation and feature-engineering pipeline."
    )
    parser.add_argument("--input", required=True, help="Path to raw labeled CSV dataset.")
    parser.add_argument("--url-col", default="url", help="Name of the URL column.")
    parser.add_argument("--label-col", default="label", help="Name of the label column.")
    parser.add_argument(
        "--out-dir",
        default="prepared_data",
        help="Output directory for .npy and .json handoff files.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on CSV rows read (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible splitting."
    )
    parser.add_argument(
        "--invert-binary-labels",
        action="store_true",
        help="Flip 0/1 labels (use for datasets like PhiUSIIL where 1=legitimate, 0=phishing).",
    )
    args = parser.parse_args()

    run_pipeline(
        input_csv=Path(args.input),
        url_col=args.url_col,
        label_col=args.label_col,
        out_dir=Path(args.out_dir),
        max_rows=args.max_rows,
        seed=args.seed,
        invert_binary_labels=args.invert_binary_labels,
    )


if __name__ == "__main__":
    main()
