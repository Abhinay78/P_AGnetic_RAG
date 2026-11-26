"""Tokenization and overlap helpers shared by retrieval and answering."""

from __future__ import annotations

import re

STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "as",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "we",
        "you",
        "your",
        "our",
        "not",
        "no",
        "do",
        "does",
        "did",
        "can",
        "could",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "how",
        "when",
        "where",
        "why",
        "about",
        "into",
        "over",
        "under",
        "than",
        "then",
        "there",
        "here",
        "also",
        "per",
        "within",
        "between",
        "both",
        "using",
        "use",
        "used",
        "after",
        "before",
        "during",
        "such",
        "other",
        "if",
        "but",
        "so",
        "just",
        "only",
        "same",
        "apply",
        "applies",
        "applied",
    }
)

_WORD = re.compile(r"[a-z0-9$]+", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def stem(token: str) -> str:
    if any(ch.isdigit() for ch in token) or "$" in token:
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD.findall(text.lower()):
        if raw in STOP or len(raw) < 2:
            continue
        token = stem(raw)
        if token in STOP or len(token) < 2:
            continue
        tokens.append(token)
    return tokens


def soft_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    score = 0.0
    used: set[str] = set()
    for token in left:
        if token in right:
            score += 1.0
            used.add(token)
            continue
        for other in right:
            if other in used or len(token) < 5 or len(other) < 5:
                continue
            if token[:5] == other[:5]:
                score += 0.7
                used.add(other)
                break
    return score


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    if not flat:
        return []
    return [part.strip() for part in _SENTENCE.split(flat) if part.strip()]


def unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        cleaned = item.strip()
        key = cleaned.lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ordered.append(cleaned)
    return ordered
