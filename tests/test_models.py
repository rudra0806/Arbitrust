"""
tests/test_models.py
--------------------
Tests for LocalModel and APIModel with mocked HTTP responses:
  - Gemini multi-part reply (joining parts, skipping thought parts)
  - Gemini MAX_TOKENS finish reason (raises 'reply truncated')
  - Gemini token counting (candidatesTokenCount + thoughtsTokenCount)
  - Ollama done_reason of 'length' (marks truncated=True)
"""

from unittest.mock import MagicMock, patch
import pytest

from gateway.models import (
    LocalModel,
    APIModel,
    resolve_local_model_config,
    resolve_api_model_config,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_API_MODELS,
)


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Ensure standard environment variables for models during testing."""
    monkeypatch.setenv("LOCAL_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("LOCAL_NUM_PREDICT", "512")
    monkeypatch.setenv("PROVIDER", "gemini")
    monkeypatch.setenv("API_MODEL", "gemini-1.5-flash")
    monkeypatch.setenv("API_KEY", "test-secret-key-12345")
    monkeypatch.setenv("API_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setattr("time.sleep", lambda s: None)


class TestGeminiModel:
    def test_gemini_multipart_reply(self):
        """Builds reply by joining all non-thought parts."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "I should think about this...", "thought": True},
                            {"text": "Part 1: Hello, "},
                            {"text": "Part 2: World!"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 8,
                "thoughtsTokenCount": 20,
            },
        }

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            result = model("test prompt")

        assert result["text"] == "Part 1: Hello, Part 2: World!"
        assert result["truncated"] is False

    def test_gemini_max_tokens_finish_reason(self):
        """Raises 'reply truncated' if finishReason is MAX_TOKENS."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Partial answer cut off"},
                        ]
                    },
                    "finishReason": "MAX_TOKENS",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 2048,
            },
        }

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            with pytest.raises(RuntimeError, match="reply truncated"):
                model("test prompt")

    def test_gemini_empty_text_raises_truncated(self):
        """Raises 'reply truncated' if the non-thought text is empty."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Only thought part", "thought": True},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 50,
            },
        }

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            with pytest.raises(RuntimeError, match="reply truncated"):
                model("test prompt")

    def test_gemini_token_counting(self):
        """tokens_out includes candidatesTokenCount PLUS thoughtsTokenCount."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Answer text"}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 15,
                "candidatesTokenCount": 25,
                "thoughtsTokenCount": 100,
            },
        }

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            result = model("test prompt")

        assert result["tokens_in"] == 15
        assert result["tokens_out"] == 125  # 25 + 100


class TestOllamaModel:
    def test_ollama_done_reason_length(self):
        """Sets truncated=True when done_reason is 'length'."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Truncated reply..."},
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 20,
            "eval_count": 512,
        }

        with patch("requests.post", return_value=mock_response):
            model = LocalModel()
            result = model("test prompt")

        assert result["truncated"] is True
        assert result["text"] == "Truncated reply..."
        assert result["tokens_in"] == 20
        assert result["tokens_out"] == 512

    def test_ollama_normal_completion(self):
        """Sets truncated=False when done_reason is normal (e.g. 'stop')."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Full reply."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 50,
        }

        with patch("requests.post", return_value=mock_response):
            model = LocalModel()
            result = model("test prompt")

        assert result["truncated"] is False


class TestRunEvalSummary:
    def test_summary_includes_truncated_count(self, capsys):
        """Verifies that _print_summary prints the truncated tasks count."""
        from benchmark.run_eval import _print_summary

        records = [
            {"correct": True, "truncated": False, "latency_s": 1.0, "est_cost_usd": 0.0},
            {"correct": False, "truncated": True, "latency_s": 2.0, "est_cost_usd": 0.0},
        ]
        _print_summary(records, "test-model")
        captured = capsys.readouterr().out
        assert "Truncated : 1" in captured

    def test_sanitize_filename_unsafe_characters(self):
        """Verifies that model names with slashes and unsafe characters are sanitized for filenames."""
        from benchmark.run_eval import _sanitize_filename

        assert _sanitize_filename("openai/gpt-oss-120b") == "openai-gpt-oss-120b"
        assert _sanitize_filename("meta-llama/Llama-3.2-3B-Instruct") == "meta-llama-Llama-3.2-3B-Instruct"
        assert _sanitize_filename('bad:model*name?with"chars<and>pipes|') == "bad-model-name-with-chars-and-pipes-"

    def test_summary_includes_skipped_invalid_count(self, capsys):
        """Verifies that _print_summary prints skipped invalid tasks and excludes them from total."""
        from benchmark.run_eval import _print_summary

        records = [
            {"id": 1, "correct": True, "truncated": False, "latency_s": 1.0, "est_cost_usd": 0.0},
            {"id": 207, "correct": False, "truncated": False, "latency_s": 2.0, "est_cost_usd": 0.0},
        ]
        _print_summary(records, "test-model")
        captured = capsys.readouterr().out
        assert "Skipped (invalid): 1" in captured
        assert "Tasks run : 1" in captured


class TestRetryLogic:
    def test_retry_captures_status_and_body_snippet(self):
        """Verifies that failure after retries includes status, body, and not None."""
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {}
        mock_response.text = '{"error": "Quota exceeded for resource"}'

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            with pytest.raises(RuntimeError) as exc_info:
                model("test prompt")

        err = str(exc_info.value)
        assert "Request failed after 3 attempts" in err
        assert "None" not in err.split("attempts:")[-1]
        assert "429" in err
        assert "Quota exceeded for resource" in err

    def test_retry_redacts_api_key(self, monkeypatch):
        """Verifies that API keys never leak into the retry error message."""
        secret_key = "very-secret-gemini-token"
        monkeypatch.setenv("API_KEY", secret_key)

        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.headers = {}
        mock_response.text = f'{{"error": "Invalid API key: {secret_key}"}}'

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            with pytest.raises(RuntimeError) as exc_info:
                model("test prompt")

        err = str(exc_info.value)
        assert secret_key not in err
        assert "<REDACTED>" in err

    def test_exponential_backoff_sleep_calls(self, monkeypatch):
        """Verifies that exponential backoff pauses (2s, 4s) occur between retries."""
        sleep_durations = []
        monkeypatch.setattr("time.sleep", lambda s: sleep_durations.append(s))

        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {}
        mock_response.text = '{"error": "Rate limit"}'

        with patch("requests.post", return_value=mock_response):
            model = APIModel()
            with pytest.raises(RuntimeError):
                model("test prompt")

        # Initial call has inter-call delay (1.5s), then 2 retries with backoff 2s and 4s
        assert 2 in sleep_durations
        assert 4 in sleep_durations


def test_api_model_masks_pii_before_gemini_call(monkeypatch):
    from gateway import models

    captured = {}

    def fake_gemini(self, prompt):
        captured["prompt"] = prompt
        return "ok", 10, 5

    monkeypatch.setattr(models.time, "sleep", lambda _: None)
    monkeypatch.setattr(models.APIModel, "_gemini_call", fake_gemini)

    m = models.APIModel()
    m.provider = "gemini"
    out = m("Contact me at alice@example.com or +91 98765 43210 using key sk-1234567890abcdef")

    assert out["text"] == "ok"
    assert "alice@example.com" not in captured["prompt"]
    assert "98765 43210" not in captured["prompt"]
    assert "sk-1234567890abcdef" not in captured["prompt"]
    assert "[EMAIL]" in captured["prompt"]
    assert "[PHONE]" in captured["prompt"]
    assert "[KEY]" in captured["prompt"]


def test_api_model_masks_pii_before_groq_call(monkeypatch):
    from gateway import models

    captured = {}

    def fake_groq(self, prompt):
        captured["prompt"] = prompt
        return "ok", 8, 4

    monkeypatch.setattr(models.time, "sleep", lambda _: None)
    monkeypatch.setattr(models.APIModel, "_groq_call", fake_groq)

    m = models.APIModel()
    m.provider = "groq"
    m("Token ghp_abcdefghijklmnopqrstuvwxyz123456 and bob@corp.org")

    assert "bob@corp.org" not in captured["prompt"]
    assert "ghp_abcdefghijklmnopqrstuvwxyz123456" not in captured["prompt"]
    assert "[EMAIL]" in captured["prompt"]
    assert "[KEY]" in captured["prompt"]


class TestSwappableModelConfig:
    def test_local_model_defaults_when_env_unset_or_empty(self, monkeypatch):
        monkeypatch.delenv("LOCAL_MODEL", raising=False)
        monkeypatch.delenv("LOCAL_MODEL_SIZE", raising=False)
        monkeypatch.delenv("LOCAL_NUM_PREDICT", raising=False)
        monkeypatch.delenv("LOCAL_NUM_CTX", raising=False)
        monkeypatch.delenv("OLLAMA_URL", raising=False)

        cfg = resolve_local_model_config()
        assert cfg["model"] == DEFAULT_LOCAL_MODEL
        assert cfg["num_predict"] == 512
        assert cfg["num_ctx"] == 2048
        assert cfg["ollama_url"] == "http://localhost:11434/api/chat"

        monkeypatch.setenv("LOCAL_MODEL", "")
        local = LocalModel()
        assert local.model == "qwen2.5:1.5b"

    def test_local_model_name_and_size_swapping(self, monkeypatch):
        from gateway.ask import LocalModelSampled

        monkeypatch.setenv("LOCAL_MODEL", "llama3.2")
        monkeypatch.setenv("LOCAL_MODEL_SIZE", "3b")
        monkeypatch.setenv("LOCAL_NUM_PREDICT", "256")
        monkeypatch.setenv("LOCAL_NUM_CTX", "4096")

        local = LocalModel()
        assert local.model == "llama3.2:3b"
        assert local.num_predict == 256
        assert local.NUM_CTX == 4096

        sampled = LocalModelSampled()
        assert sampled.model == "llama3.2:3b"
        assert sampled.num_predict == 256
        assert sampled.NUM_CTX == 4096

        # Size alone swaps tag on default model
        monkeypatch.delenv("LOCAL_MODEL", raising=False)
        monkeypatch.setenv("LOCAL_MODEL_SIZE", "7b")
        assert resolve_local_model_config()["model"] == "qwen2.5:7b"

        # Explicit constructor model overrides env size/model
        explicit = LocalModel(model="mistral:7b", num_predict=128)
        assert explicit.model == "mistral:7b"
        assert explicit.num_predict == 128

    def test_api_model_provider_and_model_defaults_and_swapping(self, monkeypatch):
        monkeypatch.delenv("PROVIDER", raising=False)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.delenv("API_MODEL", raising=False)
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        monkeypatch.delenv("GROQ_MODEL", raising=False)

        # Gemini default when API_MODEL is unset
        gemini = APIModel()
        assert gemini.provider == "gemini"
        assert gemini.model == DEFAULT_API_MODELS["gemini"]

        # Swap to groq via API_PROVIDER with GROQ_MODEL & GROQ_API_KEY fallback
        monkeypatch.delenv("API_KEY", raising=False)
        monkeypatch.setenv("API_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
        groq = APIModel()
        assert groq.provider == "groq"
        assert groq.model == "llama-3.3-70b-versatile"

        # Default model for groq when GROQ_MODEL is also unset
        monkeypatch.delenv("GROQ_MODEL", raising=False)
        assert resolve_api_model_config()["model"] == DEFAULT_API_MODELS["groq"]

        # Constructor override wins over env
        override = APIModel(provider="gemini", model="gemini-2.0-flash", api_key="direct-key")
        assert override.provider == "gemini"
        assert override.model == "gemini-2.0-flash"

        # Invalid provider / missing API key raise ValueError
        with pytest.raises(ValueError, match="Unsupported PROVIDER"):
            APIModel(provider="openai", api_key="k")
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API_KEY must be set"):
            APIModel()
