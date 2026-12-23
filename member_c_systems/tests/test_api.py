import re
import socket

import pytest
from fastapi.testclient import TestClient

from scanner import cli
from scanner.api import STATIC_DIR, create_app


@pytest.fixture(scope="module")
def client(scanner):
    return TestClient(create_app(scanner))


def test_scan_has_every_contract_field(client):
    data = client.post("/api/scan", json={"url": "http://10.0.0.1/login"}).json()
    assert {"status", "score", "predicted_label", "risk_tier", "top_contributions", "warnings",
            "latency_ms"} <= set(data["verdict"])
    assert set(data["thresholds"]) == {"low", "decision", "high"}
    assert len(data["verdict"]["top_contributions"]) == 5
    assert set(data["explanation"]) == {"explanation_status", "mode", "summary_text", "citations",
                                        "recommended_actions"}


def test_bad_requests(client):
    assert client.post("/api/scan", json={"url": "  "}).status_code == 400
    assert client.post("/api/scan", json={}).status_code == 422
    assert client.post("/api/scan", json={"url": "a.com", "model": "gpt"}).status_code == 422
    assert client.post("/api/scan", json={"url": "a" * 300_000}).status_code == 413
    assert client.post("/api/scan", content=b'{"url": "\\ud800.com"}',
                       headers={"Content-Type": "application/json"}).status_code in (200, 422)
    assert client.get("/api/export/nope").status_code == 404


def test_batch_and_download(client):
    r = client.post("/api/batch", content=b"id,link\n1,https://www.python.org\n2,http://10.0.0.1/\n3,=1+1\n")
    data = r.json()
    assert r.status_code == 200 and data["total"] == 3 and data["column"] == "link"
    assert data["top_domains"][0]["domain"] == "10.0.0.1"
    download = client.get(f"/api/export/{data['export_id']}")
    assert "attachment" in download.headers["content-disposition"] and "\"'=1+1\"" in download.text


def test_batch_problem_lists_columns(client):
    r = client.post("/api/batch", content=b"id,address\n1,a.com\n")
    assert r.status_code == 400 and r.json()["columns"] == ["id", "address"]


def test_only_this_computer_and_no_outside_content(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    page = client.get("/")
    assert "connect-src 'self'" in page.headers["content-security-policy"]
    for name in ("index.html", "style.css", "app.js", "scene.js", "logo.svg"):
        text = (STATIC_DIR / name).read_text(encoding="utf-8")
        assert not re.search(r"""(src|href|url\(|import)\s*=?\s*["']?(https?:)?//""", text)


def test_links_are_never_clickable():
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    code = re.sub(r"//.*", "", script)
    assert "innerHTML" not in code and "insertAdjacentHTML" not in code
    assert re.findall(r"href:\s*([^,]+)", code) == ["`/api/export/${encodeURIComponent(batch.export_id)}`"]


def test_whole_flow_works_with_network_blocked(monkeypatch, tmp_path, capsys):
    """Airplane mode: any DNS lookup or outgoing connection fails the test."""
    def blocked(*args, **kwargs):
        raise AssertionError("The app tried to use the network")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    assert cli.main(["scan", "https://bit.ly/3AbCdEf"]) == 0
    assert "PB-04" in capsys.readouterr().out
    source, out = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text("url\nhttps://www.python.org\nhttp://10.0.0.1/\n")
    assert cli.main(["batch", str(source), str(out)]) == 0 and out.exists()
    assert cli.main(["firewall"]) == 0
    assert cli.main(["batch", str(tmp_path / "none.csv"), str(out)]) == 2
