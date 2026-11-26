"""HTTP API for ingest, chat, and evaluation."""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agentic_rag import __version__
from agentic_rag.evaluate import run_evaluation
from agentic_rag.service import get_service

app = FastAPI(title="Agentic RAG", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


class TextDocument(BaseModel):
    name: str = Field(min_length=1)
    text: str
    title: str | None = None


@app.get("/health")
def health() -> dict:
    stats = get_service().stats()
    stats["status"] = "ok"
    stats["version"] = __version__
    return stats


@app.get("/documents")
def documents() -> dict:
    return {"documents": get_service().list_documents()}


@app.post("/documents")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict:
    service = get_service()
    results = []
    for upload in files:
        data = await upload.read()
        result = service.ingest_bytes(upload.filename or "upload.txt", data)
        results.append(result.__dict__)
    return {"results": results}


@app.post("/documents/text")
def upload_text(body: TextDocument) -> dict:
    title = body.title or body.name
    result = get_service().ingest_text(body.name, body.name, title, body.text)
    return result.__dict__


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    if not get_service().delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": document_id}


@app.post("/chat")
def chat(body: ChatRequest) -> dict:
    try:
        return get_service().ask(body.question, body.session_id).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/eval")
def evaluate() -> dict:
    service = get_service()
    if service.stats()["documents"] == 0:
        service.ensure_sample()
    return run_evaluation(service)
