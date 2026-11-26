"""Load text and PDF files and split them on headings."""

from __future__ import annotations

import io
import re
from pathlib import Path

from agentic_rag.schemas import Chunk

SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def read_text_bytes(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def read_pdf_bytes(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def load_bytes(filename: str, data: bytes) -> str | None:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return read_pdf_bytes(data)
    if suffix in SUFFIXES:
        return read_text_bytes(data)
    return None


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        match = re.match(r"^#\s+(.+)", line.strip())
        if match:
            return match.group(1).strip()
    return fallback


def _sections(text: str, title: str) -> list[tuple[str, str]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    heading = title
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((heading, body))

    for line in normalized.splitlines():
        match = _HEADING.match(line.strip())
        if match:
            flush()
            heading = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)
    flush()
    return sections or [(title, normalized.strip())]


def _windows(words: list[str], size: int, overlap: int) -> list[str]:
    if not words:
        return []
    overlap = min(overlap, max(0, size // 3))
    pieces: list[str] = []
    start = 0
    previous = -1
    while start < len(words) and start != previous:
        previous = start
        end = min(len(words), start + size)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        next_start = end - overlap
        if next_start <= start:
            break
        start = next_start
    return pieces


def _pack(body: str, size: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
    if not paragraphs:
        return []
    packed: list[str] = []
    current: list[str] = []
    count = 0
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) > size:
            if current:
                packed.append(" ".join(current))
                current, count = [], 0
            packed.extend(_windows(words, size, overlap))
            continue
        if current and count + len(words) > size:
            packed.append(" ".join(current))
            current = [paragraph]
            count = len(words)
        else:
            current.append(paragraph)
            count += len(words)
    if current:
        packed.append(" ".join(current))
    return packed


def chunk_document(
    *,
    document_id: str,
    name: str,
    source: str,
    title: str,
    text: str,
    words: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for heading, body in _sections(text, title):
        for piece in _pack(body, words, overlap):
            label = heading if heading.lower() != title.lower() else title
            if heading.lower() == title.lower():
                search_text = f"{title}\n{piece}"
            else:
                search_text = f"{title}\n{heading}\n{piece}"
            chunks.append(
                Chunk(
                    id=f"{document_id[:12]}-{position}",
                    document_id=document_id,
                    name=name,
                    source=source,
                    title=title,
                    heading=label,
                    position=position,
                    text=piece,
                    search_text=search_text,
                )
            )
            position += 1
    return chunks
