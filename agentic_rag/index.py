"""Hybrid index: hashing or neural vectors, BM25, RRF, rerank, and MMR."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import threading
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agentic_rag.config import Settings
from agentic_rag.ingest import SUFFIXES, chunk_document, extract_title, load_bytes
from agentic_rag.schemas import Chunk, Hit, IngestResult
from agentic_rag.textutil import soft_overlap, tokenize


def _normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return np.ones_like(values) if high > 0 else np.zeros_like(values)
    return (values - low) / (high - low)


class HashingEmbedder:
    name = "hash"
    semantic = False

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed_query(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vector
        grams = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = zlib.crc32(gram.encode("utf-8")) & 0xFFFFFFFF
            index = digest % self.dim
            sign = 1.0 if (digest >> 16) % 2 == 0 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector


class SentenceTransformerEmbedder:
    semantic = True

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it or set EMBEDDING_BACKEND=hash."
            ) from exc
        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"st:{model_name}"

    def embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]


def build_embedder(settings: Settings):
    backend = settings.embedding_backend
    if backend in {"", "hash"}:
        return HashingEmbedder(settings.embed_dim)
    if backend in {"sentence-transformers", "st"}:
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise ValueError(f"Unknown embedding backend: {backend}")


class BM25:
    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.count = len(corpus)
        self.avgdl = (
            sum(len(doc) for doc in corpus) / self.count if self.count else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for doc in corpus:
            document_frequency.update(set(doc))
        self.idf = {
            term: math.log(1 + (self.count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.count, dtype=np.float64)
        if not self.count or self.avgdl <= 0:
            return scores
        for index, doc in enumerate(self.corpus):
            if not doc:
                continue
            frequency = Counter(doc)
            length = len(doc)
            for term in query:
                seen = frequency.get(term)
                if not seen:
                    continue
                weight = self.idf.get(term, 0.0)
                denominator = seen + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                scores[index] += weight * seen * (self.k1 + 1) / denominator
        return scores


class Index:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = build_embedder(settings)
        self.path = settings.index_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._generation = -1
        self._chunks: list[Chunk] = []
        self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._token_lists: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        self._bm25 = BM25([])
        self._migrate()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _migrate(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    heading TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    search_text TEXT NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
                """
            )
            connection.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('generation', '0')"
            )
            connection.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('embed_dim', ?)",
                (str(self.embedder.dim),),
            )
            connection.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('embedder', ?)",
                (self.embedder.name,),
            )
            connection.commit()

    def _signature(self, text: str) -> str:
        payload = "|".join(
            [
                text,
                str(self.settings.chunk_words),
                str(self.settings.chunk_overlap),
                str(self.embedder.dim),
                self.embedder.name,
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def ingest_file(self, path: Path) -> IngestResult:
        return self.ingest_bytes(path.name, path.read_bytes(), source=str(path))

    def ingest_dir(self, path: Path) -> list[IngestResult]:
        files = sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in SUFFIXES
        )
        return [self.ingest_file(item) for item in files]

    def ingest_bytes(self, filename: str, data: bytes, source: str | None = None) -> IngestResult:
        safe_name = Path(filename).name or "upload.txt"
        loaded = load_bytes(safe_name, data)
        if loaded is None:
            return IngestResult(safe_name, 0, "unsupported")
        title = extract_title(loaded, Path(safe_name).stem.replace("-", " ").replace("_", " "))
        return self.ingest_text(safe_name, source or safe_name, title, loaded)

    def ingest_text(self, name: str, source: str, title: str, text: str) -> IngestResult:
        body = text.strip()
        if not body:
            return IngestResult(name, 0, "empty")
        signature = self._signature(body)
        document_id = hashlib.sha256(f"{name}:{signature}".encode("utf-8")).hexdigest()[:24]
        chunks = chunk_document(
            document_id=document_id,
            name=name,
            source=source,
            title=title,
            text=body,
            words=self.settings.chunk_words,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return IngestResult(name, 0, "empty")
        vectors = self.embedder.embed_many([chunk.search_text for chunk in chunks])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            with self.connect() as connection:
                existing = connection.execute(
                    "SELECT id, content_hash FROM documents WHERE name = ?",
                    (name,),
                ).fetchone()
                if existing and existing["content_hash"] == signature:
                    count = connection.execute(
                        "SELECT COUNT(*) AS n FROM chunks WHERE document_id = ?",
                        (existing["id"],),
                    ).fetchone()["n"]
                    return IngestResult(name, int(count), "skipped")
                if existing:
                    connection.execute(
                        "DELETE FROM chunks WHERE document_id = ?", (existing["id"],)
                    )
                    connection.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))
                connection.execute(
                    """
                    INSERT INTO documents(id, name, source, title, content_hash, created_at)
                    VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (document_id, name, source, title, signature, now),
                )
                connection.executemany(
                    """
                    INSERT INTO chunks(
                        id, document_id, name, source, title, heading, position,
                        text, search_text, vector
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.id,
                            chunk.document_id,
                            chunk.name,
                            chunk.source,
                            chunk.title,
                            chunk.heading,
                            chunk.position,
                            chunk.text,
                            chunk.search_text,
                            vectors[index].astype(np.float32).tobytes(),
                        )
                        for index, chunk in enumerate(chunks)
                    ],
                )
                generation = int(
                    connection.execute(
                        "SELECT value FROM meta WHERE key = 'generation'"
                    ).fetchone()["value"]
                )
                connection.execute(
                    "UPDATE meta SET value = ? WHERE key = 'generation'",
                    (str(generation + 1),),
                )
                connection.commit()
            self._generation = -1
        return IngestResult(name, len(chunks), "indexed")

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            with self.connect() as connection:
                found = connection.execute(
                    "SELECT 1 FROM documents WHERE id = ?", (document_id,)
                ).fetchone()
                if not found:
                    return False
                connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
                connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
                generation = int(
                    connection.execute(
                        "SELECT value FROM meta WHERE key = 'generation'"
                    ).fetchone()["value"]
                )
                connection.execute(
                    "UPDATE meta SET value = ? WHERE key = 'generation'",
                    (str(generation + 1),),
                )
                connection.commit()
            self._generation = -1
        return True

    def clear(self) -> None:
        with self._lock:
            with self.connect() as connection:
                connection.execute("DELETE FROM chunks")
                connection.execute("DELETE FROM documents")
                connection.execute("DELETE FROM messages")
                connection.execute(
                    "UPDATE meta SET value = '0' WHERE key = 'generation'"
                )
                connection.commit()
            self._generation = -1
            self._chunks = []
            self._matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._token_lists = []
            self._token_sets = []
            self._bm25 = BM25([])

    def list_documents(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.name, d.title, d.source,
                       (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunks
                FROM documents d
                ORDER BY d.name
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict:
        chunks, _, _ = self._snapshot()
        documents = self.list_documents()
        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            "semantic": self.embedder.semantic,
            "llm_provider": self.settings.llm_provider,
        }

    def last_user_message(self, session_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT content FROM messages
                WHERE session_id = ? AND role = 'user'
                ORDER BY id DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return None if row is None else str(row["content"])

    def add_message(self, session_id: str, role: str, content: str) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO messages(session_id, role, content, created_at)
                VALUES(?, ?, ?, ?)
                """,
                (session_id, role, content, now),
            )
            connection.commit()

    def _snapshot(self) -> tuple[list[Chunk], np.ndarray, BM25]:
        with self._lock:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT value FROM meta WHERE key = 'generation'"
                ).fetchone()
                generation = int(row["value"]) if row else 0
                stored_dim = connection.execute(
                    "SELECT value FROM meta WHERE key = 'embed_dim'"
                ).fetchone()
                if stored_dim and int(stored_dim["value"]) != self.embedder.dim:
                    raise RuntimeError(
                        "Index embedding size does not match this process. "
                        "Delete the index file and ingest again."
                    )
                if generation == self._generation:
                    return self._chunks, self._matrix, self._bm25
                rows = connection.execute(
                    """
                    SELECT id, document_id, name, source, title, heading, position,
                           text, search_text, vector
                    FROM chunks
                    ORDER BY name, position
                    """
                ).fetchall()
            chunks: list[Chunk] = []
            vectors: list[np.ndarray] = []
            for item in rows:
                chunks.append(
                    Chunk(
                        id=item["id"],
                        document_id=item["document_id"],
                        name=item["name"],
                        source=item["source"],
                        title=item["title"],
                        heading=item["heading"],
                        position=int(item["position"]),
                        text=item["text"],
                        search_text=item["search_text"],
                    )
                )
                vectors.append(np.frombuffer(item["vector"], dtype=np.float32).copy())
            self._chunks = chunks
            self._matrix = (
                np.vstack(vectors)
                if vectors
                else np.zeros((0, self.embedder.dim), dtype=np.float32)
            )
            self._token_lists = [tokenize(chunk.search_text) for chunk in chunks]
            self._token_sets = [set(tokens) for tokens in self._token_lists]
            self._bm25 = BM25(self._token_lists)
            self._generation = generation
            return self._chunks, self._matrix, self._bm25

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        limit = k or self.settings.top_k
        chunks, matrix, bm25 = self._snapshot()
        if not chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        dense = matrix @ self.embedder.embed_query(query)
        lexical = bm25.scores(query_tokens)
        fused = np.zeros(len(chunks), dtype=np.float64)
        for scores in (dense, lexical):
            order = np.argsort(-scores)
            rank = 1
            for index in order[:40]:
                if scores[index] <= 0:
                    break
                fused[int(index)] += 1.0 / (60.0 + rank)
                rank += 1
        eligible = []
        for index, score in enumerate(fused):
            if score <= 0:
                continue
            lexical_hit = float(lexical[index]) > 0
            semantic_hit = self.embedder.semantic and float(dense[index]) >= 0.32
            if lexical_hit or semantic_hit:
                eligible.append(index)
        if not eligible:
            return []
        fused_values = np.array([fused[index] for index in eligible])
        lexical_values = np.array([lexical[index] for index in eligible], dtype=np.float64)
        fused_norm = _normalize(fused_values)
        lexical_norm = _normalize(lexical_values)
        query_set = set(query_tokens)
        rerank: dict[int, float] = {}
        for position, index in enumerate(eligible):
            coverage = soft_overlap(query_set, self._token_sets[index]) / max(1, len(query_set))
            heading_terms = set(tokenize(chunks[index].heading))
            heading_bonus = 0.04 if query_set & heading_terms else 0.0
            rerank[index] = float(
                0.58 * fused_norm[position] + 0.27 * lexical_norm[position] + 0.15 * min(1.0, coverage)
                + heading_bonus
            )
        shortlist = sorted(eligible, key=lambda index: rerank[index], reverse=True)[:16]
        chosen = self._mmr(shortlist, rerank, matrix, limit)
        chosen = self._expand(chosen, chunks)
        hits = [
            Hit(
                chunk=chunks[index],
                score=float(rerank.get(index, 0.0)),
                dense=float(dense[index]),
                lexical=float(lexical[index]),
            )
            for index in chosen
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

    def _mmr(
        self,
        pool: list[int],
        relevance: dict[int, float],
        matrix: np.ndarray,
        k: int,
    ) -> list[int]:
        selected: list[int] = []
        remaining = list(pool)
        while remaining and len(selected) < k:
            best = remaining[0]
            best_value = -1e9
            for index in remaining:
                redundancy = 0.0
                if selected:
                    redundancy = max(float(matrix[index] @ matrix[other]) for other in selected)
                value = 0.72 * relevance[index] - 0.28 * redundancy
                if value > best_value:
                    best = index
                    best_value = value
            selected.append(best)
            remaining.remove(best)
        return selected

    def _expand(self, chosen: list[int], chunks: list[Chunk]) -> list[int]:
        lookup = {(chunk.document_id, chunk.position): index for index, chunk in enumerate(chunks)}
        ordered: list[int] = []
        seen: set[int] = set()
        for index in chosen:
            if index not in seen:
                ordered.append(index)
                seen.add(index)
            chunk = chunks[index]
            neighbor = lookup.get((chunk.document_id, chunk.position + 1))
            if neighbor is None or neighbor in seen:
                continue
            if chunks[neighbor].heading == chunk.heading:
                ordered.append(neighbor)
                seen.add(neighbor)
        return ordered
