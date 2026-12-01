"""
FastAPI wrapper around the verifier logic in ask.py. Exposes POST /ask
so the GUI (or any other tool) can call the router over HTTP.
"""
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from docx import Document
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict

from gateway.ask import ask
from gateway.request_log import get_history, get_stats

GUI_INDEX = Path(__file__).resolve().parent.parent / "gui" / "index.html"

ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]

app = FastAPI(title="Arbitrust")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/", response_class=FileResponse)
def serve_gui():
    return FileResponse(GUI_INDEX, media_type="text/html; charset=utf-8")


class AskRequest(BaseModel):
    prompt: str


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: str
    source: str
    samples_agreed: bool | None


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    result = ask(req.prompt, verbose=False)
    return AskResponse(**result)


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
    logo_path = GUI_INDEX.parent / "logo.png"
    if not logo_path.exists():
        return {"status": "missing"}
    return FileResponse(logo_path, media_type="image/png")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats(days: int | None = None):
    return get_stats(days=days)


@app.get("/history")
def history(limit: int = 20):
    limit = min(max(1, limit), 100)
    return get_history(limit=limit)
