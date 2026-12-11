# Arbitrust Roadmap & Changelog

## 2026-12-11 — Implemented State Update

- **Swappable Local & Cloud Model Configuration (commit `4c8e459`)**:
  Added `resolve_local_model_config()` and `resolve_api_model_config()` in `gateway/models.py` with constructor overrides and `.env`/environment variable support:
  - **Local (Ollama):** `LOCAL_MODEL` (default `qwen2.5:1.5b`), `LOCAL_MODEL_SIZE` (overrides/composes `<base>:<size>`), `LOCAL_NUM_PREDICT` (`512`), `LOCAL_NUM_CTX` (`2048`), and `OLLAMA_URL` / `LOCAL_OLLAMA_URL` (`http://localhost:11434/api/chat`), inherited by `LocalModelSampled`.
  - **Cloud API:** `PROVIDER` / `API_PROVIDER` (`gemini` or `groq`, default `gemini`), `API_MODEL` with `GEMINI_MODEL` / `GROQ_MODEL` and provider defaults (`gemini-1.5-flash` / `llama3-8b-8192`), `API_KEY` with `GEMINI_API_KEY` / `GROQ_API_KEY` fallbacks, `API_MAX_OUTPUT_TOKENS` (`2048`), and `COST_PER_M_IN` / `COST_PER_M_OUT`.
- **OpenAI-Compatible `/v1/chat/completions` Endpoint (`gateway/server.py`)**:
  Added `POST /v1/chat/completions` accepting OpenAI `ChatCompletionsRequest` payloads (`messages`, optional `model`, `temperature`, and `stream`), extracting the latest non-empty `user` prompt (supporting plain text and text-block lists) and routing directly through `ask(prompt, verbose=False)`. Supports both standard `chat.completion` JSON responses and SSE streaming (`stream=True`, returning `StreamingResponse` with `text/event-stream`, `chat.completion.chunk` payload, and `data: [DONE]`), including `arbitrust` metadata (`source`, `confidence`, `agreed_count`, `total_samples`, `cached`).
- **CORS `ALLOWED_ORIGINS` Cleanup (`gateway/server.py`)**:
  Removed `"https://xsukax.github.io"` from `ALLOWED_ORIGINS` so only local controlled origins (`http://127.0.0.1:8000` and `http://localhost:8000`) remain.
