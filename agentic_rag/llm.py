"""Answer composers: a grounded extractive model and an OpenAI-compatible chat model."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from agentic_rag.config import Settings
from agentic_rag.schemas import Citation, Hit
from agentic_rag.textutil import soft_overlap, split_sentences, tokenize

ABSTAIN = "I could not find this in the indexed documents."
_DURATION = {"long", "price", "cost", "monthly"}
_MARKER = re.compile(r"\[(\d+)\]")


@dataclass
class _Row:
    number: int
    hit: Hit
    sentence: str
    index: int
    score: float


def excerpt(hit: Hit, limit: int = 380) -> str:
    body = re.sub(r"\s+", " ", hit.chunk.text).strip()
    text = f"{hit.chunk.heading}: {body}" if hit.chunk.heading else body
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def number_hits(hits: list[Hit]) -> list[tuple[int, Hit]]:
    seen: set[str] = set()
    numbered: list[tuple[int, Hit]] = []
    for hit in hits:
        if hit.chunk.id in seen:
            continue
        seen.add(hit.chunk.id)
        numbered.append((len(numbered) + 1, hit))
    return numbered


def citations_from_markers(text: str, hits: list[Hit]) -> list[Citation]:
    numbered = dict(number_hits(hits))
    citations: list[Citation] = []
    seen: set[int] = set()
    for raw in _MARKER.findall(text):
        number = int(raw)
        if number in seen or number not in numbered:
            continue
        seen.add(number)
        hit = numbered[number]
        citations.append(
            Citation(
                n=number,
                name=hit.chunk.name,
                title=hit.chunk.title,
                heading=hit.chunk.heading,
                excerpt=excerpt(hit),
                score=round(float(hit.score), 4),
                chunk_id=hit.chunk.id,
            )
        )
    return citations


def support_ratio(answer: str, hits: list[Hit]) -> float:
    body = _MARKER.sub(" ", answer)
    sentences = [sentence for sentence in split_sentences(body) if tokenize(sentence)]
    if not sentences or not hits:
        return 1.0 if sentences == [] else 0.0
    evidence = [set(tokenize(hit.chunk.search_text)) for hit in hits]
    supported = 0
    for sentence in sentences:
        tokens = set(tokenize(sentence))
        if not tokens:
            supported += 1
            continue
        best = max((soft_overlap(tokens, bag) / len(tokens) for bag in evidence), default=0.0)
        if best >= 0.55:
            supported += 1
    return supported / len(sentences)


def _score_sentence(
    sentence: str,
    question: str,
    rewritten: str,
    heading_tokens: list[str],
    focus: list[str],
) -> float:
    sentence_terms = set(tokenize(sentence))
    question_terms = set(tokenize(question))
    rewritten_terms = set(tokenize(rewritten))
    extra = rewritten_terms - question_terms
    score = soft_overlap(question_terms, sentence_terms)
    score += 0.45 * soft_overlap(extra, sentence_terms)
    asked = question_terms | rewritten_terms
    if _DURATION.intersection(asked) and re.search(r"\d", sentence):
        score += 1.5
    score += min(0.4, 0.15 * soft_overlap(asked, set(heading_tokens)))
    lowered = sentence.lower()
    for item in focus:
        if item.lower() in lowered:
            score += 1.25
    return score


class ExtractiveGenerator:
    """Quote the best source sentences instead of calling a hosted model."""

    def generate(
        self,
        question: str,
        rewritten: str,
        hits: list[Hit],
        route: str,
        entity_keys: list[str],
        focus: list[str],
    ) -> tuple[str, list[Citation]]:
        rows: list[_Row] = []
        for number, hit in number_hits(hits):
            heading_tokens = tokenize(hit.chunk.heading) + tokenize(hit.chunk.title)
            for index, sentence in enumerate(split_sentences(hit.chunk.text)):
                if len(tokenize(sentence)) < 4:
                    continue
                rows.append(
                    _Row(
                        number=number,
                        hit=hit,
                        sentence=sentence,
                        index=index,
                        score=_score_sentence(
                            sentence, question, rewritten, heading_tokens, focus
                        ),
                    )
                )
        if not rows:
            return ABSTAIN, []

        selected: list[_Row] = []
        used: set[str] = set()
        per_chunk: dict[str, int] = {}

        def take(row: _Row) -> bool:
            key = row.sentence.strip().lower()
            if key in used or per_chunk.get(row.hit.chunk.id, 0) >= 2:
                return False
            selected.append(row)
            used.add(key)
            per_chunk[row.hit.chunk.id] = per_chunk.get(row.hit.chunk.id, 0) + 1
            return True

        if route == "compare":
            for key in entity_keys:
                pool = [row for row in rows if key.lower() in row.sentence.lower() and row.score > 0]
                if pool:
                    take(max(pool, key=lambda row: row.score))
        for term in focus:
            owned = [
                row
                for row in rows
                if term.lower() in row.sentence.lower()
                and re.search(r"\bown", row.sentence, re.I)
                and row.score > 0
            ]
            pool = owned or [
                row for row in rows if term.lower() in row.sentence.lower() and row.score > 0
            ]
            if pool:
                take(max(pool, key=lambda row: row.score))
        for row in sorted(rows, key=lambda item: item.score, reverse=True):
            if len(selected) >= 4:
                break
            if row.score <= 0:
                continue
            take(row)
        if not selected:
            take(max(rows, key=lambda row: row.score))
        selected.sort(key=lambda row: (row.number, row.index))
        text = " ".join(f"{row.sentence} [{row.number}]" for row in selected)
        return text, citations_from_markers(text, hits)


class ChatClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def complete(self, messages: list[dict], temperature: float = 0.0) -> str:
        if not self.settings.llm_api_key and "api.openai.com" in self.settings.llm_base_url:
            raise RuntimeError("LLM_API_KEY is not set.")
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"
        payload = {
            "model": self.settings.llm_model,
            "temperature": temperature,
            "messages": messages,
        }
        with httpx.Client(timeout=self.settings.llm_timeout) as client:
            response = client.post(
                f"{self.settings.llm_base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            body = response.json()
        return str(body["choices"][0]["message"]["content"]).strip()


class OpenAIGenerator:
    def __init__(self, settings: Settings) -> None:
        self.client = ChatClient(settings)

    def generate(
        self,
        question: str,
        rewritten: str,
        hits: list[Hit],
        route: str,
        entity_keys: list[str],
        focus: list[str],
    ) -> tuple[str, list[Citation]]:
        blocks = []
        for number, hit in number_hits(hits):
            blocks.append(
                f"[{number}] {hit.chunk.name} | {hit.chunk.heading}\n{hit.chunk.text[:1200]}"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer only from the numbered sources. Cite them inline as [n]. "
                    "If the sources do not contain the answer, say you cannot find it "
                    "in the documents. Do not use outside knowledge."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Interpreted question: {rewritten}\n"
                    f"Route: {route}\n\n"
                    + "\n\n".join(blocks)
                ),
            },
        ]
        text = self.client.complete(messages)
        return text, citations_from_markers(text, hits)


class GeneratorRouter:
    """Prefer a hosted model when configured, and quote sources if that call fails."""

    def __init__(self, settings: Settings) -> None:
        self.fallback = ExtractiveGenerator()
        self.primary = OpenAIGenerator(settings) if settings.llm_provider == "openai" else None

    def generate(self, *args, **kwargs) -> tuple[tuple[str, list[Citation]], str | None]:
        if self.primary is None:
            return self.fallback.generate(*args, **kwargs), None
        try:
            return self.primary.generate(*args, **kwargs), None
        except Exception as exc:
            return self.fallback.generate(*args, **kwargs), str(exc)
