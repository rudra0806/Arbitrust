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


def test_admin_token_auth_check(monkeypatch):
    import pytest
    from fastapi import HTTPException
    import gateway.server as srv

    # Protected routes must all register _require_admin_token
    protected_paths = {"/stats", "/history", "/history/reset"}
    found_deps = {}
    for route in srv.app.routes:
        path = getattr(route, "path", None)
        if path in protected_paths:
            found_deps[path] = [d.call for d in route.dependant.dependencies]
    assert set(found_deps.keys()) == protected_paths
    for path, calls in found_deps.items():
        assert srv._require_admin_token in calls, f"{path} missing _require_admin_token"

    # When ARBITRUST_ADMIN_TOKEN is unset, access is allowed without header
    monkeypatch.delenv("ARBITRUST_ADMIN_TOKEN", raising=False)
    srv._require_admin_token(x_arbitrust_key=None)

    # When ARBITRUST_ADMIN_TOKEN is set: missing -> 401, invalid -> 403, valid -> allowed
    monkeypatch.setenv("ARBITRUST_ADMIN_TOKEN", "super-secret-token")

    with pytest.raises(HTTPException) as exc_missing:
        srv._require_admin_token(x_arbitrust_key=None)
    assert exc_missing.value.status_code == 401

    with pytest.raises(HTTPException) as exc_invalid:
        srv._require_admin_token(x_arbitrust_key="wrong-token")
    assert exc_invalid.value.status_code == 403

    srv._require_admin_token(x_arbitrust_key="super-secret-token")
