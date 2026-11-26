"""Runtime settings loaded from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw) if raw else default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


@dataclass
class Settings:
    index_path: Path = ROOT / "storage" / "index.sqlite"
    sample_dir: Path = ROOT / "data" / "sample"
    eval_path: Path = ROOT / "data" / "eval" / "questions.json"
    embed_dim: int = 384
    chunk_words: int = 120
    chunk_overlap: int = 24
    top_k: int = 6
    max_steps: int = 4
    embedding_backend: str = "hash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "extractive"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            index_path=_path("RAG_INDEX_PATH", ROOT / "storage" / "index.sqlite"),
            sample_dir=_path("RAG_DATA_DIR", ROOT / "data" / "sample"),
            eval_path=_path("RAG_EVAL_PATH", ROOT / "data" / "eval" / "questions.json"),
            embed_dim=_int("EMBED_DIM", 384),
            chunk_words=_int("CHUNK_WORDS", 120),
            chunk_overlap=_int("CHUNK_OVERLAP", 24),
            top_k=_int("TOP_K", 6),
            max_steps=_int("AGENT_MAX_STEPS", 4),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "hash").strip().lower(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ).strip(),
            llm_provider=os.getenv("LLM_PROVIDER", "extractive").strip().lower(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "",
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            llm_timeout=float(os.getenv("LLM_TIMEOUT", "60")),
        )
