"""The playbook must never change a score, label or tier: on, off, missing, broken or hostile."""
import ast
import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scanner import sidecar
from scanner.api import create_app
from scanner.cli import FIREWALL_CASES, HostilePlaybook

URLS = ["https://www.python.org", "http://192.168.10.5:8080/bank/login", "https://bit.ly/3AbCdEf",
        "https://github.com/numpy/numpy", "https://www.my-local-bakery-shop.co.uk", "javascript:1"]


def without_time(verdict: dict) -> dict:
    return {k: v for k, v in verdict.items() if k != "latency_ms"}


@pytest.mark.parametrize("model", ["mlp_v1", "logreg_v1"])
@pytest.mark.parametrize("url", URLS)
def test_verdict_is_identical_in_every_playbook_state(scanner, url, model):
    results = []
    for _, make, enabled in FIREWALL_CASES:
        client = TestClient(create_app(scanner, make()))
        body = {"url": url, "model": model, "explain": enabled}
        results.append(without_time(client.post("/api/scan", json=body).json()["verdict"]))
    assert all(r == results[0] for r in results)


def test_verdict_object_is_untouched_by_a_hostile_playbook(scanner):
    v = scanner.scan(URLS[1])
    before = dataclasses.asdict(v)
    note = sidecar.explain_safely(v, HostilePlaybook())
    assert dataclasses.asdict(v) == before
    assert set(note) == set(sidecar.OUTPUT_KEYS)  # its fake score and tier were dropped


def test_missing_and_damaged_index_only_lose_the_explanation(scanner, tmp_path):
    damaged = tmp_path / "index.json"
    for text in (None, "{not json", '{"cards": [], "documents": [], "fingerprint": "x"}'):
        if text is not None:
            damaged.write_text(text)
        book = sidecar.load_playbook(damaged)
        assert book is None
        note = sidecar.explain_safely(scanner.scan(URLS[1]), book)
        assert note["explanation_status"] == "unavailable"
        assert note["summary_text"] == "Explanations unavailable."


def test_sidecar_never_receives_the_url(scanner):
    summary = sidecar.summary_for_sidecar(scanner.scan("http://secret-name.xyz/private/login"))
    assert set(summary) == {"risk_tier", "predicted_label", "score", "top_contributions", "warnings"}
    assert "secret-name" not in str(summary)


def test_engine_does_not_import_the_sidecar():
    tree = ast.parse((Path(__file__).parents[1] / "scanner/engine.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any("sidecar" in n for n in names)
