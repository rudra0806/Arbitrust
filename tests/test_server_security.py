from fastapi.testclient import TestClient
from gateway.server import app

client = TestClient(app)


def test_root_serves_gui_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Arbitrust" in resp.text


def test_cors_blocks_untrusted_origin():
    resp = client.options(
        "/ask",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.headers.get("access-control-allow-origin") != "https://evil.example"


def test_cors_allows_local_origin():
    resp = client.options(
        "/ask",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"


def test_post_history_reset_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import gateway.request_log as rl
    import gateway.server as srv

    db_file = tmp_path / "server_reset_test.db"
    monkeypatch.setenv("ARBITRUST_DB", str(db_file))

    rl.log_request(
        source="calculator",
        latency_s=0.01,
        prompt="days until friday",
        samples_agreed=None,
        api_cost_usd=0.0,
        est_avoided_usd=0.0003,
        db_path=db_file,
    )
    assert rl.get_stats(db_path=db_file)["total_requests"] == 1

    client = TestClient(srv.app)
    resp = client.post("/history/reset")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["deleted"] == 1
    assert payload["history"] == []
    assert payload["stats"]["total_requests"] == 0
