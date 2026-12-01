"""
tests/test_request_log.py
-------------------------
Tests for SQLite request logging, savings estimation, and server endpoints.
"""

import os
import sqlite3
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

import gateway.request_log
from gateway.request_log import (
    log_request,
    get_stats,
    get_history,
    calculate_cost,
    get_db_path,
    _get_connection,
    _init_db,
    CALCULATOR_ASSUMED_TOKENS_IN,
    CALCULATOR_ASSUMED_TOKENS_OUT,
)
from gateway.ask import ask
from gateway.server import app


# ---------------------------------------------------------------------------
# Direct unit tests for gateway/request_log.py
# ---------------------------------------------------------------------------

class TestRequestLogDirect:
    def test_calculate_cost(self, monkeypatch):
        monkeypatch.setenv("COST_PER_M_IN", "2.0")
        monkeypatch.setenv("COST_PER_M_OUT", "10.0")

        # 1,000 in = $0.002, 500 out = $0.005 -> $0.007
        cost = calculate_cost(1000, 500)
        assert pytest.approx(cost, rel=1e-5) == 0.007

        # Defaults when invalid or unset
        monkeypatch.delenv("COST_PER_M_IN", raising=False)
        monkeypatch.delenv("COST_PER_M_OUT", raising=False)
        assert calculate_cost(1000, 500) == 0.0

    def test_log_request_and_get_stats(self):
        # Empty stats
        stats = get_stats()
        assert stats["total_requests"] == 0
        assert stats["pct_without_api"] == 0.0
        assert stats["first_request_ts"] is None

        # Insert 2 local, 1 api, 1 calculator, 1 error
        log_request("local", latency_s=0.2, prompt="p1", samples_agreed=True, api_cost_usd=0.0, est_avoided_usd=0.01)
        log_request("local", latency_s=0.4, prompt="p2", samples_agreed=True, api_cost_usd=0.0, est_avoided_usd=0.015)
        log_request("api", latency_s=1.0, prompt="p3", samples_agreed=False, api_cost_usd=0.05, est_avoided_usd=0.0)
        log_request("calculator", latency_s=0.01, prompt="p4", samples_agreed=None, api_cost_usd=0.0, est_avoided_usd=0.005)
        log_request("error", latency_s=0.5, prompt="p5", samples_agreed=False, api_cost_usd=0.0, est_avoided_usd=0.0)

        stats = get_stats()
        assert stats["total_requests"] == 5
        assert stats["counts"]["local"] == 2
        assert stats["percentages"]["local"] == 40.0
        assert pytest.approx(stats["avg_latency_s"]["local"]) == 0.3

        assert stats["counts"]["api"] == 1
        assert stats["percentages"]["api"] == 20.0
        assert pytest.approx(stats["avg_latency_s"]["api"]) == 1.0

        assert stats["counts"]["calculator"] == 1
        assert stats["percentages"]["calculator"] == 20.0

        assert stats["counts"]["error"] == 1
        assert stats["percentages"]["error"] == 20.0

        # local (2) + calculator (1) = 3 out of 5 = 60.0%
        assert stats["pct_without_api"] == 60.0
        assert pytest.approx(stats["total_api_cost_usd"]) == 0.05
        assert pytest.approx(stats["total_est_avoided_usd"]) == 0.03
        assert stats["first_request_ts"] is not None

    def test_get_stats_days_filter(self):
        db_path = get_db_path()
        conn = _get_connection(db_path)
        _init_db(conn)

        old_ts = (datetime.now(timezone.utc) - timedelta(days=15)).isoformat()
        recent_ts = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()

        with conn:
            conn.execute(
                "INSERT INTO requests (ts, source, samples_agreed, latency_s, api_cost_usd, est_avoided_usd, prompt_chars) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (old_ts, "api", 0, 1.0, 0.10, 0.0, 10),
            )
            conn.execute(
                "INSERT INTO requests (ts, source, samples_agreed, latency_s, api_cost_usd, est_avoided_usd, prompt_chars) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (recent_ts, "local", 1, 0.2, 0.0, 0.05, 10),
            )
        conn.close()

        all_stats = get_stats(days=None)
        assert all_stats["total_requests"] == 2

        filtered_stats = get_stats(days=7)
        assert filtered_stats["total_requests"] == 1
        assert filtered_stats["counts"]["local"] == 1
        assert filtered_stats["counts"]["api"] == 0

    def test_prompt_text_opt_in(self, monkeypatch):
        # By default ARBITRUST_LOG_PROMPTS is unset/not 1 -> prompt_text is NULL
        monkeypatch.delenv("ARBITRUST_LOG_PROMPTS", raising=False)
        log_request("local", latency_s=0.1, prompt="Secret prompt 1")

        db_path = get_db_path()
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT prompt_text, prompt_chars FROM requests WHERE prompt_chars = ?", (len("Secret prompt 1"),)).fetchone()
        conn.close()
        assert row is not None
        assert row[0] is None
        assert row[1] == len("Secret prompt 1")

        # Opt in with ARBITRUST_LOG_PROMPTS="1"
        monkeypatch.setenv("ARBITRUST_LOG_PROMPTS", "1")
        log_request("local", latency_s=0.1, prompt="Secret prompt 2")

        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT prompt_text, prompt_chars FROM requests WHERE prompt_text IS NOT NULL").fetchone()
        conn.close()
        assert row is not None
        assert row[0] == "Secret prompt 2"

    def test_get_history_omits_prompt_text(self, monkeypatch):
        monkeypatch.setenv("ARBITRUST_LOG_PROMPTS", "1")
        for i in range(5):
            log_request("local", latency_s=0.1 * i, prompt=f"Prompt {i}")

        history = get_history(limit=3)
        assert len(history) == 3
        for item in history:
            assert "prompt_text" not in item
            assert "source" in item
            assert "latency_s" in item
            assert "ts" in item

    def test_log_request_fails_silently_on_error(self, monkeypatch, capsys):
        monkeypatch.setattr(gateway.request_log, "_WARNED", False)

        with patch("gateway.request_log._get_connection", side_effect=sqlite3.OperationalError("disk full")):
            # Must not raise an exception
            try:
                log_request("local", latency_s=0.1, prompt="test")
                log_request("local", latency_s=0.1, prompt="test")
            except Exception as e:
                pytest.fail(f"log_request raised an unexpected exception: {e}")

        # Check stderr warning printed at most once
        captured = capsys.readouterr()
        assert "warning: arbitrust request logging failed:" in captured.err.lower()
        assert captured.err.lower().count("warning: arbitrust request logging failed:") == 1


# ---------------------------------------------------------------------------
# Integration tests with ask()
# ---------------------------------------------------------------------------

class TestAskLoggingIntegration:
    def test_ask_calculator_logs_request(self):
        prompt = "what day will it be 3 days after Monday"
        res = ask(prompt, verbose=False, log=True)
        assert res["source"] == "calculator"

        history = get_history(limit=1)
        assert len(history) == 1
        assert history[0]["source"] == "calculator"
        assert history[0]["samples_agreed"] is None

    def test_ask_local_agreement_logs_request(self, monkeypatch):
        monkeypatch.setenv("COST_PER_M_IN", "1.0")
        monkeypatch.setenv("COST_PER_M_OUT", "2.0")

        prompt = "What is 10 + 20?"
        replies = [
            {"text": "The answer is 30.", "tokens_in": 10, "tokens_out": 5},
            {"text": "The answer is 30.", "tokens_in": 10, "tokens_out": 5},
            {"text": "The answer is 30.", "tokens_in": 10, "tokens_out": 5},
        ]
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            res = ask(prompt, verbose=False, log=True)
            assert res["source"] == "local"
            assert res["samples_agreed"] is True

        history = get_history(limit=1)
        assert len(history) == 1
        assert history[0]["source"] == "local"
        assert history[0]["samples_agreed"] == 1
        assert history[0]["api_cost_usd"] == 0.0
        assert history[0]["est_avoided_usd"] > 0.0

    def test_ask_api_escalation_logs_request(self, monkeypatch):
        prompt = "Creative prompt"
        replies = [
            {"text": "Answer A", "tokens_in": 10, "tokens_out": 5},
            {"text": "Answer B", "tokens_in": 10, "tokens_out": 5},
            {"text": "Answer C", "tokens_in": 10, "tokens_out": 5},
        ]
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = lambda p: {"text": "API response", "est_cost_usd": 0.0042, "tokens_in": 15, "tokens_out": 20}
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False, log=True)
            assert res["source"] == "api"
            assert res["samples_agreed"] is False

        history = get_history(limit=1)
        assert len(history) == 1
        assert history[0]["source"] == "api"
        assert history[0]["samples_agreed"] == 0
        assert pytest.approx(history[0]["api_cost_usd"]) == 0.0042
        assert history[0]["est_avoided_usd"] == 0.0

    def test_ask_error_logs_request(self):
        prompt = "Creative prompt failing API"
        replies = [
            {"text": "Answer A"},
            {"text": "Answer B"},
            {"text": "Answer C"},
        ]
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = RuntimeError("API rate limited")
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False, log=True)
            assert res["source"] == "unverified"
            assert res["answer"] == "Answer A"

        history = get_history(limit=1)
        assert len(history) == 1
        assert history[0]["source"] == "unverified"

    def test_ask_log_false_does_not_log(self):
        prompt = "what day will it be 1 days after Sunday"
        ask(prompt, verbose=False, log=False)
        assert len(get_history()) == 0


# ---------------------------------------------------------------------------
# Server endpoint tests via TestClient
# ---------------------------------------------------------------------------

class TestServerEndpoints:
    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_get_stats_endpoint(self, client):
        log_request("local", latency_s=0.2, prompt="p1", samples_agreed=True, api_cost_usd=0.0, est_avoided_usd=0.01)
        log_request("api", latency_s=1.0, prompt="p2", samples_agreed=False, api_cost_usd=0.05, est_avoided_usd=0.0)

        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_requests"] == 2
        assert data["pct_without_api"] == 50.0

        # Query param ?days=30
        resp_days = client.get("/stats?days=30")
        assert resp_days.status_code == 200
        assert resp_days.json()["total_requests"] == 2

    def test_get_history_endpoint(self, client):
        for i in range(10):
            log_request("calculator", latency_s=0.01 * i, prompt=f"Prompt {i}")

        response = client.get("/history?limit=4")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 4
        for row in data:
            assert "prompt_text" not in row

    def test_post_ask_endpoint_logs_and_returns_valid_response(self, client):
        with patch("gateway.server.ask") as mock_ask:
            mock_ask.return_value = {
                "answer": "Tuesday",
                "source": "calculator",
                "samples_agreed": None,
                "extra_key": "ignore_me",
            }
            response = client.post("/ask", json={"prompt": "What day is after Monday?"})
            assert response.status_code == 200
            data = response.json()
            assert data["answer"] == "Tuesday"
            assert data["source"] == "calculator"
            assert data["samples_agreed"] is None


def test_clear_history_removes_rows_and_resets_stats(tmp_path):
    import gateway.request_log as rl

    db_file = tmp_path / "reset_test.db"
    rl.log_request(
        source="local",
        latency_s=0.12,
        prompt="what is 2+2",
        samples_agreed=True,
        api_cost_usd=0.0,
        est_avoided_usd=0.0005,
        db_path=db_file,
    )
    rl.log_request(
        source="api",
        latency_s=1.45,
        prompt="explain compiler passes",
        samples_agreed=None,
        api_cost_usd=0.002,
        est_avoided_usd=0.0,
        db_path=db_file,
    )

    assert rl.get_stats(db_path=db_file)["total_requests"] == 2
    assert len(rl.get_history(limit=10, db_path=db_file)) == 2

    deleted = rl.clear_history(db_path=db_file)
    assert deleted == 2
    assert rl.get_stats(db_path=db_file)["total_requests"] == 0
    assert rl.get_stats(db_path=db_file)["pct_without_api"] == 0.0
    assert rl.get_history(limit=10, db_path=db_file) == []
