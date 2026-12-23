import dataclasses
import json
import time

import numpy as np
import pytest

from scanner import teammates as tm
from scanner.engine import HIGH, INVALID, LOW

ODD_INPUTS = ["", "   ", None, 42, "hello", "http://", "http://[::1", "http://a..b.com", "http://x.com:abc/",
              "http://exa mple.com", "a\x00b.com", "\ud800.com", "http://\uff0fevil.com",
              "http://good.com\\@evil.com/", "<script>alert(1)</script>"]


def test_labels_are_the_right_way_round(scanner):
    """Guards against the PhiUSIIL label flip (1 = legitimate in the raw file)."""
    assert scanner.info["invert_binary_labels"] is True
    for model in scanner.models:
        for safe in ("https://www.python.org", "https://www.wikipedia.org", "https://www.hbl.com"):
            assert scanner.scan(safe, model).risk_tier == LOW
        for bad in ("http://192.168.10.5:8080/bank/login", "https://paypal.com@evil-site.xyz/login",
                    "http://paypal.com.secure-account.verify-user.xyz/update"):
            v = scanner.scan(bad, model)
            assert (v.risk_tier, v.predicted_label) == (HIGH, "malicious")


def test_features_match_member_a_exactly(scanner):
    """Our scaling must equal Member A's formula, or live scores differ from training."""
    result = tm.url_features.extract_url_features("https://www.example.com/a-b?x=1")
    row = np.array(tm.url_features.feature_vector(result["features"]))
    s = scanner.info["scaler"]
    std = np.array(s["std"])
    expected = (row - np.array(s["mean"])) / np.where(std < s["eps"], 1.0, std)
    assert np.allclose(scanner._scale([row])[0], expected)
    assert tm.url_features._OFFLINE_EXTRACTOR is None  # same parser as the training run


@pytest.mark.parametrize("url", ODD_INPUTS)
def test_broken_input_is_invalid_with_reason(scanner, url):
    v = scanner.scan(url)
    assert (v.status, v.risk_tier, v.score) == ("invalid", INVALID, None)
    assert v.reason
    json.dumps(v.to_dict(), ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html,x", "mailto:a@b.com", "ftp://x.com/a"])
def test_other_schemes_are_not_scored(scanner, url):
    v = scanner.scan(url)
    assert v.status == "unsupported_scheme" and v.score is None and v.reason


@pytest.mark.parametrize("url,code", [
    ("login-bank.xyz/a", "scheme_missing"), ("https://bit.ly/x", "shortener"),
    ("http://10.0.0.1/", "ip_address"), ("http://[2001:db8::1]/", "ip_address"),
    ("http://a.com@b.com/", "at_sign"), ("http://xn--pple-43d.com/", "lookalike_letters"),
    ("http://аpple.com/", "lookalike_letters"), ("https://a.com/?u=http://b.com", "hidden_link"),
    ("http://a.com:8080/", "unusual_port"), ("https://github.com/numpy/numpy", "shape_only"),
    ("https://a.com/" + "x" * 9000, "very_long_url")])
def test_warnings(scanner, url, code):
    v = scanner.scan(url)
    assert v.status == "ok" and code in [w.code for w in v.warnings]


def test_dropping_the_scheme_does_not_lower_the_score(scanner):
    assert scanner.scan("evil-login.xyz/a").score == scanner.scan("http://evil-login.xyz/a").score


def test_real_owner_is_shown(scanner):
    v = scanner.scan("https://paypal.com@www.evil-site.xyz:81/login?a=1#b")
    assert v.domain == "evil-site.xyz"
    assert [(p.kind, p.text) for p in v.parts] == [
        ("scheme", "https://"), ("userinfo", "paypal.com@"), ("subdomain", "www."),
        ("domain", "evil-site.xyz"), ("port", ":81"), ("path", "/login"), ("query", "?a=1"),
        ("fragment", "#b")]


def test_verdict_is_frozen(scanner):
    v = scanner.scan("https://www.python.org")
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.score = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.top_contributions[0].contribution = 0.0


def test_logreg_clues_are_exact_weights(scanner):
    """For logistic regression, all contributions plus the bias must equal the logit."""
    model = scanner.models["logreg_v1"]
    result = tm.url_features.extract_url_features("https://www.example.com/a")
    X = scanner._scale([tm.url_features.feature_vector(result["features"])])
    p = model.predict_proba(X)[0]
    assert tm.feature_contributions(model, X).sum() + model.bias == pytest.approx(np.log(p / (1 - p)))


def test_batch_equals_single(scanner):
    urls = ["https://www.python.org", "", "http://10.0.0.1/login", "javascript:1", "a.com/x"]
    for url, v in zip(urls, scanner.scan_many(urls)):
        single = scanner.scan(url)
        assert v.risk_tier == single.risk_tier
        assert v.score == (None if single.score is None else pytest.approx(single.score))


def test_speed(scanner):
    times = []
    for i in range(300):
        t = time.perf_counter()
        scanner.scan(f"https://www.shop{i}.com/item?id={i}")
        times.append(time.perf_counter() - t)
    assert np.percentile(times, 95) < 0.050
    t = time.perf_counter()
    scanner.scan_many([f"https://www.shop{i}.com/item?id={i}" for i in range(5000)])
    assert 5000 / (time.perf_counter() - t) >= 1000
