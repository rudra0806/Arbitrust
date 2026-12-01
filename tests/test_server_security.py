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
