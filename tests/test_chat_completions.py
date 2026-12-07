"""
tests/test_chat_completions.py
------------------------------
Unit tests for POST /v1/chat/completions in gateway/server.py.
"""

from unittest.mock import patch
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from gateway.server import (
    app,
    ChatCompletionsRequest,
    chat_completions_endpoint,
)


class TestChatCompletionsEndpoint:
    def test_route_registered(self):
        routes = {
            r.path: getattr(r, "methods", set())
            for r in app.routes
            if getattr(r, "path", None) == "/v1/chat/completions"
        }
        assert "/v1/chat/completions" in routes
        assert "POST" in routes["/v1/chat/completions"]

    def test_chat_completions_success_and_arbitrust_metadata(self):
        mock_result = {
            "answer": "391",
            "source": "local",
            "samples_agreed": True,
            "agreed_count": 3,
            "total_samples": 3,
            "confidence": 1.0,
            "cached": False,
        }
        req = ChatCompletionsRequest.model_validate(
            {
                "model": "qwen2.5:1.5b",
                "temperature": 0.2,
                "messages": [{"role": "user", "content": "What is 17 * 23?"}],
            }
        )
        with patch("gateway.server.ask", return_value=mock_result) as mock_ask:
            resp = chat_completions_endpoint(req)

        mock_ask.assert_called_once_with("What is 17 * 23?", verbose=False)
        body = resp.model_dump()
        assert body["id"].startswith("chatcmpl-")
        assert body["object"] == "chat.completion"
        assert isinstance(body["created"], int)
        assert body["model"] == "qwen2.5:1.5b"
        assert len(body["choices"]) == 1
        assert body["choices"][0]["index"] == 0
        assert body["choices"][0]["message"] == {"role": "assistant", "content": "391"}
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["arbitrust"] == {
            "source": "local",
            "confidence": 1.0,
            "agreed_count": 3,
            "total_samples": 3,
            "cached": False,
        }

    def test_multiturn_message_extraction(self):
        mock_result = {
            "answer": "$60",
            "source": "calculator",
            "samples_agreed": None,
            "agreed_count": None,
            "total_samples": None,
            "confidence": 1.0,
            "cached": True,
        }
        req = ChatCompletionsRequest.model_validate(
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "25% off $80"},
                        ],
                    },
                ]
            }
        )
        with patch("gateway.server.ask", return_value=mock_result) as mock_ask:
            resp = chat_completions_endpoint(req)

        mock_ask.assert_called_once_with("25% off $80", verbose=False)
        body = resp.model_dump()
        assert body["model"] == "arbitrust"
        assert body["choices"][0]["message"]["content"] == "$60"
        assert body["arbitrust"]["cached"] is True
        assert body["arbitrust"]["confidence"] == 1.0

    def test_empty_and_invalid_messages_handling(self):
        # Empty messages list
        with pytest.raises(HTTPException) as exc_empty:
            chat_completions_endpoint(ChatCompletionsRequest.model_validate({"messages": []}))
        assert exc_empty.value.status_code == 400

        # No user role present
        with pytest.raises(HTTPException) as exc_no_user:
            chat_completions_endpoint(
                ChatCompletionsRequest.model_validate(
                    {"messages": [{"role": "system", "content": "Only system"}]}
                )
            )
        assert exc_no_user.value.status_code == 400

        # Blank user content
        with pytest.raises(HTTPException) as exc_blank:
            chat_completions_endpoint(
                ChatCompletionsRequest.model_validate(
                    {"messages": [{"role": "user", "content": "   \n  "}]}
                )
            )
        assert exc_blank.value.status_code == 400

        # Invalid payload schema (wrong type for messages)
        with pytest.raises(ValidationError):
            ChatCompletionsRequest.model_validate({"messages": "not-a-list"})
