import json

import pytest

from scanner import sidecar


def test_card_count_and_index_is_current(tmp_path):
    fresh = sidecar.build_index(index_path=tmp_path / "index.json")
    saved = json.loads(sidecar.INDEX_PATH.read_text(encoding="utf-8"))
    assert 12 <= len(fresh["cards"]) <= 18
    assert fresh == saved, "Cards changed. Run: python -m scanner.cli build-kb"


@pytest.mark.parametrize("url,card", [
    ("http://192.168.10.5:8080/bank/login", "PB-01"), ("https://paypal.com@evil.xyz/login", "PB-02"),
    ("http://xn--pple-43d.com/", "PB-03"), ("https://bit.ly/3AbCdEf", "PB-04"),
    ("http://evil.xyz/login/verify", "PB-05"), ("https://a.com/go?u=http://evil.com", "PB-10"),
    ("https://github.com/numpy/numpy", "PB-14"), ("https://www.python.org", "PB-15")])
def test_right_card_is_found(scanner, playbook, url, card):
    note = sidecar.explain_safely(scanner.scan(url), playbook)
    assert note["explanation_status"] == "ok"
    assert card in [c["card_id"] for c in note["citations"]]
    assert note["recommended_actions"]


def test_text_agrees_with_the_verdict(scanner, playbook):
    for url in ("https://www.python.org", "http://10.0.0.1/login"):
        v = scanner.scan(url)
        assert v.risk_tier in sidecar.explain_safely(v, playbook)["summary_text"]


def test_bm25_by_hand():
    search = sidecar.BM25([{"port": 1, "x": 1}, {"port": 3, "x": 1}, {"other": 2}])
    assert [i for i, _ in search.rank(["port"])] == [1, 0]
    assert search.rank(["nothing"]) == []
