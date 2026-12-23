"""Scoring engine: URL text in, immutable Verdict out.

This module never imports the playbook sidecar. The dependency runs one way only
(sidecar -> reads a copy of the verdict), which is what makes the firewall hold.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time

import numpy as np

from . import teammates as tm

BUNDLE_DIR = tm.MEMBER_C_DIR / "model_bundle"
MODEL_CLASSES = {"mlp_v1": tm.MLP, "logreg_v1": tm.LogisticRegression}
DEFAULT_MODEL = "mlp_v1"
TOP_K = 5

LOW, MEDIUM, HIGH, INVALID = "Low Risk", "Medium / Uncertain", "High Risk", "Invalid"

FEATURE_LABELS = {
    "raw_length": "Total link length",
    "had_scheme": "Starts with http:// or https://",
    "is_https": "Uses https",
    "host_length": "Length of the site name",
    "path_length": "Length of the path",
    "query_length": "Length of the ?query part",
    "path_depth": "Folders in the path",
    "query_param_count": "Query parameters",
    "subdomain_count": "Subdomain levels",
    "dot_count": "Dots in the link",
    "hyphen_count": "Hyphens in the link",
    "underscore_count": "Underscores in the link",
    "slash_count": "Slashes in the link",
    "digit_count": "Digits in the link",
    "digit_ratio": "Share of digits",
    "upper_ratio": "Share of capital letters",
    "special_char_ratio": "Share of special characters",
    "host_entropy": "Randomness of the site name",
    "path_entropy": "Randomness of the path",
    "is_ip_literal": "IP address instead of a name",
    "has_non_standard_port": "Unusual port number",
    "has_at_symbol": "Contains an @ sign",
    "has_double_slash_redirect": "Extra // inside the link",
    "has_punycode_or_non_ascii": "Punycode or non-English letters",
    "percent_encoded_count": "%-encoded characters",
    "is_shortener": "Known link shortener",
    "suspicious_keyword_count": "Phishing words (login, verify, ...)",
    "has_embedded_http": "Another http link hidden inside",
}
YES_NO = {"had_scheme", "is_https", "is_ip_literal", "has_non_standard_port", "has_at_symbol",
          "has_double_slash_redirect", "has_punycode_or_non_ascii", "is_shortener",
          "has_embedded_http"}

# Features that are a recognisable trick on their own (not just "long" or "many dots").
CLASSIC_TRICKS = ("is_ip_literal", "has_non_standard_port", "has_at_symbol",
                  "has_double_slash_redirect", "has_punycode_or_non_ascii", "is_shortener",
                  "suspicious_keyword_count", "has_embedded_http")

REASONS = {
    "empty_url": "The link is empty.",
    "not_a_string": "The link is not text.",
    "control_chars": "The link contains hidden control characters.",
    "malformed_url": "The link is broken and cannot be read.",
    "malformed_host": "The site name in the link is broken.",
    "missing_host": "The link has no site name.",
    "missing_domain": "This does not look like a web address (no domain such as example.com).",
    "backslash_in_host": "The link has a backslash before the site name ends, so different "
                         "programs would open different sites. Do not open it.",
    "unreadable_text": "The link contains characters that cannot be read.",
}

WARNING_TEXT = {
    "scheme_missing": "No http:// or https:// was given, so http:// was assumed. That raises the "
                      "score. Paste the full link for a fairer result.",
    "very_long_url": "The link is longer than 8,192 characters. Only the first part was read.",
    "shortener": "This is a link shortener. The final destination is hidden, so the score "
                 "describes only the short link.",
    "ip_address": "The link uses a raw IP address instead of a site name.",
    "at_sign": "The link contains an @ sign. When it comes before the site name, everything in "
               "front of it is ignored by the browser.",
    "lookalike_letters": "The link uses punycode or non-English letters, which can imitate a "
                         "known site name.",
    "hidden_link": "The link carries a second address or an extra // inside it and may send you "
                   "onward to another site.",
    "unusual_port": "The link uses an unusual port number.",
    "login_words": "The link contains words often used in phishing, such as login or verify.",
    "shape_only": "No classic trick was found; the score comes from the general shape of the link. "
                  "All safe links in the training data were plain https://www. homepages, so "
                  "normal links with a path or without www. can score too high. Check manually.",
    "models_disagree": "The two models disagree about this link. Treat the result as uncertain.",
}


@dataclass(frozen=True, slots=True)
class Contribution:
    feature: str
    label: str
    value: str
    contribution: float     # signed effect on the logit
    direction: str          # "raises" or "lowers"


@dataclass(frozen=True, slots=True)
class Warn:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class Part:
    kind: str               # scheme, userinfo, subdomain, domain, port, path, query, fragment
    text: str


@dataclass(frozen=True, slots=True)
class Verdict:
    """Read-only result. Assigning to any field raises FrozenInstanceError."""
    url: str
    status: str             # ok, invalid, unsupported_scheme
    reason: str | None
    score: float | None
    predicted_label: str | None
    risk_tier: str
    model: str
    other_model: str | None
    other_score: float | None
    other_tier: str | None
    domain: str
    parts: tuple[Part, ...]
    top_contributions: tuple[Contribution, ...]
    warnings: tuple[Warn, ...]
    latency_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def readable(text: str) -> str:
    """Make any Python string safe to encode as UTF-8 (lone surrogates become '?')."""
    return text.encode("utf-8", "replace").decode("utf-8")


def split_for_display(url: str, etld1: str) -> tuple[Part, ...]:
    """Cut a link into labelled pieces so the UI can show who really owns it."""
    parts, rest = [], url
    match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", rest)
    if match:
        parts.append(Part("scheme", match.group()))
        rest = rest[match.end():]
    end = re.search(r"[/?#]", rest)
    authority, tail = (rest[:end.start()], rest[end.start():]) if end else (rest, "")
    if "@" in authority:
        user, authority = authority.rsplit("@", 1)
        parts.append(Part("userinfo", user + "@"))
    port = re.search(r":\d*$", authority)
    host = authority[:port.start()] if port else authority
    bare = host.strip("[]").rstrip(".").lower()
    if etld1 and bare != etld1 and bare.endswith("." + etld1):
        cut = host.lower().rfind(etld1)
        parts.append(Part("subdomain", host[:cut]))
        host = host[cut:]
    parts.append(Part("domain", host))
    if port:
        parts.append(Part("port", port.group()))
    tail, hash_, fragment = tail.partition("#")
    path, question, query = tail.partition("?")
    for kind, text in (("path", path), ("query", question + query), ("fragment", hash_ + fragment)):
        if text:
            parts.append(Part(kind, text))
    return tuple(parts)


class Scanner:
    def __init__(self, bundle_dir: Path = BUNDLE_DIR):
        bundle_dir = Path(bundle_dir)
        self.info = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
        scaler = self.info["scaler"]
        self.feature_names = list(scaler["feature_names"])
        if self.feature_names != tm.url_features.FEATURE_NAMES:
            raise ValueError("Model bundle and url_features.py use different features. "
                             "Run: python -m scanner.build_bundle")
        self._mean = np.asarray(scaler["mean"], dtype=np.float64)
        std = np.asarray(scaler["std"], dtype=np.float64)
        self._constant = std < float(scaler["eps"])
        self._std = np.where(self._constant, 1.0, std)
        self.models, self.thresholds = {}, {}
        for name, cls in MODEL_CLASSES.items():
            self.models[name] = cls.load(bundle_dir / f"{name}.npz")
            meta = self.info["models"][name]
            self.thresholds[name] = {
                "low": meta["risk_tiers"]["low_to_medium"],
                "decision": meta["validation_threshold"]["threshold"],
                "high": meta["risk_tiers"]["medium_to_high"],
            }

    # ---------- parsing ----------
    @staticmethod
    def _parse(raw):
        """Return (display_url, feature_result, warning_codes) or a failure reason."""
        if not isinstance(raw, str):
            return "", None, "invalid", REASONS["not_a_string"], []
        text = raw.strip()
        shown = readable(text)[:tm.url_features.MAX_URL_LENGTH]
        if readable(text) != text:
            return shown, None, "invalid", REASONS["unreadable_text"], []
        codes = []
        try:
            _, had_scheme, unsupported = tm.url_features._detect_scheme(text)
            if text and not had_scheme and not unsupported:
                # Every training link had a scheme. Scoring a bare "evil.xyz/login" as-is would
                # give it fewer slashes than any training link, which the models read as "safe".
                text = "http://" + text
                codes.append("scheme_missing")
            result = tm.url_features.extract_url_features(text)
        except Exception:  # a hostile string must never crash a batch
            return shown, None, "invalid", REASONS["malformed_url"], []
        if not shown:
            return shown, None, "invalid", REASONS["empty_url"], []
        if result["status"] == "unsupported_scheme":
            scheme = result["error_reason"].split(":", 1)[1]
            return shown, None, "unsupported_scheme", (
                f"'{scheme}:' is not a normal web link, so it was not scored. Do not open it "
                "unless you know what it does."), []
        if result["status"] != "ok":
            return shown, None, "invalid", REASONS.get(result["error_reason"],
                                                       REASONS["malformed_url"]), []
        authority = re.split(r"[/?#]", text.split("://", 1)[1], maxsplit=1)[0]
        if "\\" in authority:
            return shown, None, "invalid", REASONS["backslash_in_host"], []
        host = tm.url_features.parse_domain_safe(text)["hostname"]
        # "http://3232235777/" is a real trick (an IP written as one number), so keep numbers.
        if "." not in host and ":" not in host and not re.match(r"^\d[0-9a-fx]*$", host):
            return shown, None, "invalid", REASONS["missing_domain"], []
        return shown, result, "ok", None, codes

    # ---------- scoring ----------
    def _tier(self, model: str, score: float) -> str:
        t = self.thresholds[model]
        return HIGH if score >= t["high"] else MEDIUM if score >= t["low"] else LOW

    def _scale(self, rows) -> np.ndarray:
        X = (np.asarray(rows, dtype=np.float64) - self._mean) / self._std
        # Columns that never changed in training (had_scheme, upper_ratio) taught the models
        # nothing, so they are held at the training mean instead of adding noise.
        X[:, self._constant] = 0.0
        return X

    def scan(self, url, model: str = DEFAULT_MODEL) -> Verdict:
        return self.scan_many([url], model)[0]

    def scan_many(self, urls, model: str = DEFAULT_MODEL) -> list[Verdict]:
        if model not in self.models:
            raise ValueError(f"Unknown model '{model}'. Choose from: {', '.join(self.models)}")
        started = time.perf_counter()
        parsed = [self._parse(u) for u in urls]
        good = [i for i, p in enumerate(parsed) if p[2] == "ok"]
        other = next(name for name in self.models if name != model)
        if good:
            X = self._scale([tm.url_features.feature_vector(parsed[i][1]["features"]) for i in good])
            scores = self.models[model].predict_proba(X)
            other_scores = self.models[other].predict_proba(X)
            effects = tm.feature_contributions(self.models[model], X)
            order = np.argsort(-np.abs(effects), axis=1, kind="stable")[:, :TOP_K]
        position = {i: k for k, i in enumerate(good)}

        drafts = []
        for i, (shown, result, status, reason, codes) in enumerate(parsed):
            if status != "ok":
                drafts.append(dict(url=shown, status=status, reason=reason, score=None,
                                   predicted_label=None, risk_tier=INVALID, model=model,
                                   other_model=None, other_score=None, other_tier=None, domain="",
                                   parts=(), top_contributions=(), warnings=()))
                continue
            k = position[i]
            score, other_score = float(scores[k]), float(other_scores[k])
            tier, other_tier = self._tier(model, score), self._tier(other, other_score)
            features = result["features"]
            drafts.append(dict(
                url=shown, status="ok", reason=None, score=score,
                predicted_label=("malicious" if score >= self.thresholds[model]["decision"]
                                 else "benign"),
                risk_tier=tier, model=model, other_model=other, other_score=other_score,
                other_tier=other_tier, domain=result["etld1"],
                parts=split_for_display(shown, result["etld1"]),
                top_contributions=self._contributions(features, effects[k], order[k]),
                warnings=self._warnings(codes, result, tier, other_tier)))
        per_url = (time.perf_counter() - started) * 1000 / max(len(drafts), 1)
        return [Verdict(**d, latency_ms=round(per_url, 3)) for d in drafts]

    def _contributions(self, features, effects, order):
        out = []
        for j in order:
            effect = float(effects[j])
            if effect == 0.0:
                continue
            name = self.feature_names[j]
            value = features[name]
            shown = (("yes" if value else "no") if name in YES_NO else
                     f"{value:.0%}" if name.endswith("_ratio") else f"{value:.3g}"
                     if name.endswith("entropy") else str(int(value)))
            out.append(Contribution(name, FEATURE_LABELS[name], shown, effect,
                                    "raises" if effect > 0 else "lowers"))
        return tuple(out)

    @staticmethod
    def _warnings(codes, result, tier, other_tier):
        features, codes = result["features"], list(codes)
        if "very_long_url_truncated_for_parsing" in result["warnings"]:
            codes.append("very_long_url")
        for feature, code in (("is_shortener", "shortener"), ("is_ip_literal", "ip_address"),
                              ("has_at_symbol", "at_sign"),
                              ("has_punycode_or_non_ascii", "lookalike_letters"),
                              ("has_embedded_http", "hidden_link"),
                              ("has_double_slash_redirect", "hidden_link"),
                              ("has_non_standard_port", "unusual_port"),
                              ("suspicious_keyword_count", "login_words")):
            if features[feature] and code not in codes:
                codes.append(code)
        if tier != LOW and not any(features[f] for f in CLASSIC_TRICKS):
            codes.append("shape_only")
        if {tier, other_tier} == {LOW, HIGH}:
            codes.append("models_disagree")
        return tuple(Warn(c, WARNING_TEXT[c]) for c in codes)
