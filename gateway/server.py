"""
FastAPI wrapper around the verifier logic in ask.py. Exposes POST /ask
so the GUI (or any other tool) can call the router over HTTP.
"""
import hmac
import json
import os
import sys
import time
import uuid
from io import BytesIO
from importlib import resources
from pathlib import Path
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

from docx import Document
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

from gateway.ask import ask
from gateway.request_log import get_history, clear_history, get_stats

def _resolve_gui_asset(filename: str) -> Path:
    """Resolve a GUI asset from packaged resources or the source repository."""
    search_candidates: list[Path] = []

    try:
        pkg_root = resources.files("gateway")
        for rel in (("gui", filename),):
            node = pkg_root.joinpath(*rel)
            if node.is_file():
                try:
                    p = Path(node)
                    if p.exists():
                        return p
                except TypeError:
                    pass
                cache_dir = Path(tempfile.gettempdir()) / "arbitrust_gui_cache"
                cache_dir.mkdir(parents=True, exist_ok=True)
                cached = cache_dir / filename
                cached.write_bytes(node.read_bytes())
                return cached
    except (ModuleNotFoundError, TypeError, FileNotFoundError, OSError):
        pass

    here = Path(__file__).resolve()
    search_candidates.extend([
        here.parent / "gui" / filename,
        here.parent.parent / "gui" / filename,
        here.parent.parent.parent / "gui" / filename,
    ])

    for candidate in search_candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"GUI asset '{filename}' not found. Searched: " + ", ".join(str(c) for c in search_candidates)
    )



ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]

BOOT_ID = uuid.uuid4().hex

app = FastAPI(title="Arbitrust")


@app.get("/session")
def get_session():
    return {"boot_id": BOOT_ID}

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/", response_class=FileResponse)
def serve_gui():
    return FileResponse(
        _resolve_gui_asset("index.html"),
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


class AskRequest(BaseModel):
    prompt: str


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: str
    source: str
    samples_agreed: bool | None
    agreed_count: int | None = None
    total_samples: int | None = None
    confidence: float | None = None


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    result = ask(req.prompt, verbose=False)
    return AskResponse(**result)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: str | list | None = ""


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    messages: list[ChatMessage]
    model: str | None = "arbitrust"
    temperature: float | None = None
    stream: bool = False


class ChatCompletionChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionChoiceMessage
    finish_reason: str = "stop"


class ArbitrustMetadata(BaseModel):
    source: str
    confidence: float | None = None
    agreed_count: int | None = None
    total_samples: int | None = None
    cached: bool = False


class ChatCompletionsResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    arbitrust: ArbitrustMetadata


def _extract_message_text(content: str | list | None) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type", "text") == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def _extract_user_prompt(messages: list[ChatMessage]) -> str:
    if not messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")
    for msg in reversed(messages):
        if msg.role.strip().lower() == "user":
            text = _extract_message_text(msg.content)
            if text:
                return text
    raise HTTPException(status_code=400, detail="messages must contain a non-empty user message")


@app.post("/v1/chat/completions", response_model=ChatCompletionsResponse)
def chat_completions_endpoint(req: ChatCompletionsRequest):
    prompt = _extract_user_prompt(req.messages)
    result = ask(prompt, verbose=False)
    model_name = (req.model or "").strip() or "arbitrust"

    if req.stream:
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                created_ts = int(time.time())
    
                def _event_stream():
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": result["answer"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "arbitrust": {
                            "source": result["source"],
                            "confidence": result.get("confidence"),
                            "agreed_count": result.get("agreed_count"),
                            "total_samples": result.get("total_samples"),
                            "cached": bool(result.get("cached", False)),
                        },
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
    
                return StreamingResponse(_event_stream(), media_type="text/event-stream")

    return ChatCompletionsResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        object="chat.completion",
        created=int(time.time()),
        model=(req.model or "").strip() or "arbitrust",
    
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionChoiceMessage(
                    role="assistant",
                    content=result["answer"],
                ),
                finish_reason="stop",
            )
        ],
        arbitrust=ArbitrustMetadata(
            source=result["source"],
            confidence=result.get("confidence"),
            agreed_count=result.get("agreed_count"),
            total_samples=result.get("total_samples"),
            cached=bool(result.get("cached", False)),
        ),
    )


class DownloadRequest(BaseModel):
    prompt: str
    answer: str
    source: str


@app.post("/download")
def download_docx(req: DownloadRequest):
    doc = Document()
    doc.add_heading("Arbitrust \u2014 Answer", level=1)
    doc.add_heading("Question", level=2)
    doc.add_paragraph(req.prompt)
    doc.add_heading(f"Answer ({req.source})", level=2)
    doc.add_paragraph(req.answer)

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)

    return Response(
        content=buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": "attachment; filename=arbitrust-answer.docx"},
    )


@app.get("/logo")
def serve_logo():
    logo_path = _resolve_gui_asset("logo.png")
    if not logo_path.exists():
        return {"status": "missing"}
    return FileResponse(logo_path, media_type="image/png")


@app.get("/health")
def health():
    return {"status": "ok"}


def _require_admin_token(
    x_arbitrust_key: str | None = Header(default=None, alias="X-Arbitrust-Key"),
) -> None:
    """Enforce X-Arbitrust-Key against ARBITRUST_ADMIN_TOKEN when configured."""
    expected = os.getenv("ARBITRUST_ADMIN_TOKEN", "").strip()
    if not expected:
        return
    if x_arbitrust_key is None or x_arbitrust_key == "":
        raise HTTPException(status_code=401, detail="Missing X-Arbitrust-Key header")
    if not hmac.compare_digest(x_arbitrust_key, expected):
        raise HTTPException(status_code=403, detail="Invalid X-Arbitrust-Key header")


@app.get("/stats", dependencies=[Depends(_require_admin_token)])
def stats(days: int | None = None):
    return get_stats(days=days)


@app.get("/history", dependencies=[Depends(_require_admin_token)])
def history(limit: int = 20):
    limit = min(max(1, limit), 100)
    return get_history(limit=limit)


@app.post("/history/reset", dependencies=[Depends(_require_admin_token)])
def reset_history_endpoint():
    deleted = clear_history()
    return {"deleted": deleted, "stats": get_stats(), "history": []}
