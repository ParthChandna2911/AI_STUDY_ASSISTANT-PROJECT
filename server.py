from __future__ import annotations

import base64
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import backend as be

app = FastAPI(title="StudyAI")

# ── Static files ──────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ── In-memory session store (single-user dev mode) ────────
_sessions: dict[str, dict[str, Any]] = {}


def _get_doc(session_id: str) -> dict[str, Any]:
    doc = _sessions.get(session_id)
    if not doc:
        raise HTTPException(400, "No document found. Upload a PDF first.")
    return doc


# ── Routes ────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    file_bytes = await file.read()
    try:
        doc = be.prepare_document(file_bytes, file.filename)
    except be.PipelineError as exc:
        raise HTTPException(422, str(exc))

    session_id = str(uuid.uuid4())
    _sessions[session_id] = doc
    return {
        "session_id": session_id,
        "file_name": doc["name"],
        "chunk_count": doc["chunk_count"],
    }


@app.post("/generate")
async def generate(
    session_id: str = Form(...),
    choice: str = Form(...),
    difficulty: str = Form(...),
    backend: str = Form(...),
):
    doc = _get_doc(session_id)
    if choice not in be.OUTPUT_OPTIONS:
        raise HTTPException(400, f"Invalid choice. Options: {be.OUTPUT_OPTIONS}")
    if difficulty not in be.DIFFICULTY_OPTIONS:
        raise HTTPException(400, f"Invalid difficulty. Options: {be.DIFFICULTY_OPTIONS}")
    if backend not in be.BACKEND_OPTIONS:
        raise HTTPException(400, f"Invalid backend. Options: {be.BACKEND_OPTIONS}")
    try:
        output = be.generate_content(choice, difficulty, backend, doc)
    except be.PipelineError as exc:
        raise HTTPException(422, str(exc))
    return {"output": output}


@app.post("/chat")
async def chat(
    session_id: str = Form(...),
    question: str = Form(...),
    backend: str = Form(...),
    generated_output: str = Form(default=""),
):
    doc = _get_doc(session_id)
    try:
        result = be.answer_question(question, backend, doc, generated_output)
    except be.PipelineError as exc:
        raise HTTPException(422, str(exc))

    # Encode local SVG diagrams as base64 data URIs
    for v in result.get("visuals", []):
        if v.get("type") == "local":
            path = Path(v.get("image_path", ""))
            if path.exists():
                svg_bytes = path.read_bytes()
                b64 = base64.b64encode(svg_bytes).decode()
                v["data_uri"] = f"data:image/svg+xml;base64,{b64}"

    return result


@app.post("/flashcards")
async def flashcards(
    session_id: str = Form(...),
    count: int = Form(default=10),
    difficulty: str = Form(default="Medium"),
    backend: str = Form(...),
):
    doc = _get_doc(session_id)
    if difficulty not in be.DIFFICULTY_OPTIONS:
        raise HTTPException(400, "Invalid difficulty.")
    if backend not in be.BACKEND_OPTIONS:
        raise HTTPException(400, "Invalid backend.")
    try:
        cards = be.generate_flashcards(count, difficulty, backend, doc)
    except be.PipelineError as exc:
        raise HTTPException(422, str(exc))
    return {"cards": cards}


@app.post("/download")
async def download(text: str = Form(...), output_type: str = Form(default="Study Material")):
    try:
        buf = be.create_pdf(text, output_type)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="study_material.pdf"'},
    )
