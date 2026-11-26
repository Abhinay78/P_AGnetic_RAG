"""Application facade shared by the CLI, API, and UI."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from agentic_rag.agent import Agent
from agentic_rag.config import Settings
from agentic_rag.index import Index
from agentic_rag.schemas import Answer, IngestResult

_service: RAGService | None = None
_guard = threading.Lock()


class RAGService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.index = Index(self.settings)
        self.agent = Agent(self.settings)
        self._lock = threading.RLock()

    def stats(self) -> dict:
        return self.index.stats()

    def list_documents(self) -> list[dict]:
        return self.index.list_documents()

    def ingest_dir(self, path: Path) -> list[IngestResult]:
        with self._lock:
            return self.index.ingest_dir(path)

    def ingest_file(self, path: Path) -> IngestResult:
        with self._lock:
            return self.index.ingest_file(path)

    def ingest_bytes(self, filename: str, data: bytes) -> IngestResult:
        with self._lock:
            return self.index.ingest_bytes(filename, data)

    def ingest_text(self, name: str, source: str, title: str, text: str) -> IngestResult:
        with self._lock:
            return self.index.ingest_text(name, source, title, text)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            return self.index.delete_document(document_id)

    def clear(self) -> None:
        with self._lock:
            self.index.clear()

    def ensure_sample(self) -> list[IngestResult]:
        with self._lock:
            if self.index.stats()["documents"] == 0 and self.settings.sample_dir.exists():
                return self.index.ingest_dir(self.settings.sample_dir)
            return []

    def ask(self, question: str, session_id: str = "default") -> Answer:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question is empty.")
        session_id = (session_id or "default").strip() or "default"
        started = time.perf_counter()
        with self._lock:
            previous = self.index.last_user_message(session_id)
            documents = self.index.stats()["documents"]
            answer = self.agent.run(cleaned, previous, self.index, documents)
            answer.session_id = session_id
            answer.elapsed_ms = int((time.perf_counter() - started) * 1000)
            self.index.add_message(session_id, "user", cleaned)
            self.index.add_message(session_id, "assistant", answer.text)
            return answer


def get_service() -> RAGService:
    global _service
    with _guard:
        if _service is None:
            _service = RAGService(Settings.from_env())
        return _service


def reset_service(settings: Settings | None = None) -> RAGService:
    global _service
    with _guard:
        _service = RAGService(settings or Settings.from_env())
        return _service
