"""Plan, retrieve, critique, and answer. The planner can call search more than once."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentic_rag.config import Settings
from agentic_rag.llm import ABSTAIN, GeneratorRouter, support_ratio
from agentic_rag.schemas import Answer, Hit, Step
from agentic_rag.textutil import soft_overlap, split_sentences, tokenize, unique

GREETING = (
    "Hello. Ask a question about the documents in the index and I will answer with citations."
)
EMPTY_INDEX = "The index is empty. Ingest documents and ask again."

_GREET = re.compile(
    r"^(hi|hello|hey|thanks|thank you|good morning|good afternoon)\b[.!\s]*$",
    re.I,
)
_COMPARE = re.compile(r"\b(compare|versus|vs\.?|difference between)\b", re.I)
_ANAPHORA_START = re.compile(
    r"^(and\s+|so\s+)?(does|do|did|is|are|was|were|what about|how about)\b",
    re.I,
)
_ANAPHORA_WORD = re.compile(r"\b(that|this|it|they|those|these)\b", re.I)
_START_PRONOUN = re.compile(r"^(it|they|that|this|those|these)\b", re.I)
_CLAUSE = re.compile(
    r"\b(?:who|which(?:\s+team)?)\s+owns\s+the\s+.+?\s+that\s+(.+)$",
    re.I,
)
_NAME = re.compile(r"\b(?:was|is) the ([A-Z][A-Za-z0-9]+(?: [A-Z][A-Za-z0-9]+)*)")


@dataclass
class Plan:
    action: str
    queries: list[str]
    reason: str
    focus: list[str] = field(default_factory=list)


@dataclass
class Observation:
    kind: str
    query: str
    hits: list[Hit]


def route_query(question: str) -> str:
    text = question.strip()
    if _GREET.match(text):
        return "greeting"
    if _COMPARE.search(text):
        return "compare"
    if restricting_clause(text) or text.count("?") > 1:
        return "multi_hop"
    return "lookup"


def restricting_clause(question: str) -> str | None:
    match = _CLAUSE.search(question.strip())
    if not match:
        return None
    clause = match.group(1).strip(" ?.")
    return clause or None


def has_anaphora(question: str) -> bool:
    text = question.strip()
    if _START_PRONOUN.match(text):
        return True
    if re.match(r"^(what|how) about\b", text, re.I):
        return True
    return bool(_ANAPHORA_START.match(text) and _ANAPHORA_WORD.search(text))


def rewrite_question(question: str, previous: str | None) -> str:
    if previous and has_anaphora(question):
        return f"{previous.rstrip(' ?.')}. {question}"
    return question


def compare_sides(question: str) -> tuple[str, str]:
    patterns = (
        r"compare\s+(.+?)\s+and\s+(.+)",
        r"difference between\s+(.+?)\s+and\s+(.+)",
        r"(.+?)\s+versus\s+(.+)",
        r"(.+?)\s+vs\.?\s+(.+)",
    )
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            return match.group(1).strip(" .?"), match.group(2).strip(" .?")
    return "", ""


def compare_queries(question: str) -> list[str]:
    left, right = compare_sides(question)
    if not left or not right:
        return []
    left_words, right_words = left.split(), right.split()
    if len(left_words) == 1 and len(right_words) > 1:
        left = f"{left_words[0]} {' '.join(right_words[1:])}"
    elif len(right_words) == 1 and len(left_words) > 1:
        right = f"{right_words[0]} {' '.join(left_words[1:])}"
    return [left, right]


def entity_keys(question: str) -> list[str]:
    keys: list[str] = []
    for side in compare_sides(question):
        words = re.findall(r"[A-Za-z0-9$]+", side)
        if words:
            keys.append(words[0])
    return keys


def initial_queries(question: str, rewritten: str, route: str) -> list[str]:
    clause = restricting_clause(question)
    if route == "multi_hop" and clause:
        return [clause]
    queries = [rewritten]
    if route == "compare":
        queries.extend(compare_queries(question))
    return unique(queries)


def ownership_targets(question: str, hits: list[Hit]) -> list[str]:
    if restricting_clause(question) is None:
        return []
    names: list[str] = []
    for hit in hits:
        for sentence in split_sentences(hit.chunk.text):
            match = _NAME.search(sentence)
            if match:
                names.append(match.group(1).strip())
    return unique(names)[:2]


def coverage(query: str, hits: list[Hit]) -> float:
    terms = set(tokenize(query))
    if not terms or not hits:
        return 0.0
    best = 0.0
    for hit in hits:
        overlap = soft_overlap(terms, set(tokenize(hit.chunk.search_text)))
        best = max(best, overlap / len(terms))
    return best


def missing_terms(question: str, hits: list[Hit]) -> list[str]:
    present: set[str] = set()
    for hit in hits:
        present.update(tokenize(hit.chunk.search_text))
    return [token for token in unique(tokenize(question)) if token not in present]


def merge_hits(existing: list[Hit], fresh: list[Hit], limit: int = 12) -> list[Hit]:
    by_id = {hit.chunk.id: hit for hit in existing}
    for hit in fresh:
        current = by_id.get(hit.chunk.id)
        if current is None or hit.score > current.score:
            by_id[hit.chunk.id] = hit
    return sorted(by_id.values(), key=lambda hit: hit.score, reverse=True)[:limit]


def format_hits(query: str, hits: list[Hit]) -> str:
    if not hits:
        return f"{query} -> no hits"
    preview = ", ".join(f"{hit.chunk.name} ({hit.score:.2f})" for hit in hits[:4])
    return f"{query} -> {preview}"


def parse_planner_output(text: str) -> Plan | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("action") not in {"search", "answer"}:
        return None
    queries: list[str] = []
    raw_queries = data.get("queries") or []
    if isinstance(raw_queries, list):
        queries = unique([item for item in raw_queries if isinstance(item, str)])[:3]
    if data["action"] == "search" and not queries:
        return None
    reason = str(data.get("reason") or "").strip()[:240] or data["action"]
    return Plan(data["action"], queries, reason, [])


class HeuristicPlanner:
    def plan(
        self,
        question: str,
        rewritten: str,
        route: str,
        observations: list[Observation],
        evidence: list[Hit],
    ) -> Plan:
        searches = [item for item in observations if item.kind == "search"]
        if not searches:
            return Plan(
                "search",
                initial_queries(question, rewritten, route),
                "Retrieve evidence for the question.",
            )
        searched = {item.query.lower() for item in searches}
        if len(searches) == 1 and route == "multi_hop":
            names = ownership_targets(question, evidence)
            queries = [f"who owns the {name}" for name in names]
            queries = [query for query in queries if query.lower() not in searched]
            if queries:
                focus = [query.removeprefix("who owns the ") for query in queries]
                return Plan(
                    "search",
                    queries,
                    f"Look up the owner of {', '.join(focus)}.",
                    focus,
                )
        if len(searches) == 1 and coverage(rewritten, evidence) < 0.12:
            broadened = " ".join(unique(tokenize(rewritten)))
            if broadened and broadened.lower() not in searched:
                return Plan("search", [broadened], "Broaden a weak first search.")
        return Plan("answer", [], "Answer from the retrieved evidence.")


class LLMPlanner:
    """Ask a chat model for the next tool call, and use the heuristic if that fails."""

    def __init__(self, settings: Settings, fallback: HeuristicPlanner) -> None:
        from agentic_rag.llm import ChatClient

        self.client = ChatClient(settings)
        self.fallback = fallback

    def plan(self, question, rewritten, route, observations, evidence) -> Plan:
        observed = [
            {
                "query": item.query,
                "hits": [hit.chunk.name for hit in item.hits[:4]],
            }
            for item in observations
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You plan retrieval for a RAG agent. "
                    'Return only JSON: {"action":"search"|"answer","queries":["..."],"reason":"..."}. '
                    "Search again when a fact needed by the question is not in the observations. "
                    "Answer once the observations contain the facts."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "rewritten": rewritten,
                        "route": route,
                        "observations": observed,
                    }
                ),
            },
        ]
        try:
            plan = parse_planner_output(self.client.complete(messages))
        except Exception:
            return self.fallback.plan(question, rewritten, route, observations, evidence)
        if plan is None or (plan.action == "answer" and not observations):
            return self.fallback.plan(question, rewritten, route, observations, evidence)
        return plan


def build_planner(settings: Settings):
    heuristic = HeuristicPlanner()
    if settings.llm_provider == "openai":
        return LLMPlanner(settings, heuristic)
    return heuristic


class Agent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.generator = GeneratorRouter(settings)
        self.planner = build_planner(settings)

    def run(self, question: str, previous: str | None, retriever, documents: int) -> Answer:
        route = route_query(question)
        rewritten = rewrite_question(question, previous)
        if route == "greeting":
            return Answer(question, GREETING, route, rewritten, support=1.0, steps=[Step("route", route)])
        if documents <= 0:
            return Answer(
                question,
                EMPTY_INDEX,
                "empty",
                rewritten,
                support=0.0,
                steps=[Step("route", "empty")],
            )

        steps = [Step("route", route)]
        if rewritten != question:
            steps.append(Step("rewrite", rewritten))
        observations: list[Observation] = []
        evidence: list[Hit] = []
        focus: list[str] = []
        for _ in range(self.settings.max_steps):
            plan = self.planner.plan(question, rewritten, route, observations, evidence)
            steps.append(Step(plan.action, plan.reason))
            focus.extend(plan.focus)
            if plan.action != "search":
                break
            for query in plan.queries:
                hits = retriever.search(query, self.settings.top_k)
                observations.append(Observation("search", query, hits))
                evidence = merge_hits(evidence, hits)
                steps.append(Step("search", format_hits(query, hits)))
        else:
            steps.append(Step("answer", "Stopped after the step budget."))

        if not evidence:
            return Answer(question, ABSTAIN, route, rewritten, steps=steps, support=0.0)

        keys = entity_keys(question) if route == "compare" else []
        (text, citations), error = self.generator.generate(
            question, rewritten, evidence, route, keys, unique(focus)
        )
        if error:
            steps.append(Step("llm", f"Fell back to extractive answers: {error}"))
        ratio = support_ratio(text, evidence) if citations else 0.0
        steps.append(Step("critique", f"Groundedness {ratio:.0%}."))
        if citations and ratio < 0.55:
            missing = missing_terms(question, evidence)
            if missing:
                query = " ".join(missing[:8])
                hits = retriever.search(query, self.settings.top_k)
                evidence = merge_hits(evidence, hits)
                steps.append(Step("search", format_hits(query, hits)))
                (text, citations), error = self.generator.generate(
                    question, rewritten, evidence, route, keys, unique(focus)
                )
                if error:
                    steps.append(Step("llm", f"Fell back to extractive answers: {error}"))
                ratio = support_ratio(text, evidence) if citations else 0.0
                steps.append(Step("critique", f"Groundedness {ratio:.0%} after another search."))
        if not citations:
            text = ABSTAIN
            ratio = 0.0
        return Answer(
            question=question,
            text=text,
            route=route,
            rewritten=rewritten,
            citations=citations,
            steps=steps,
            support=ratio,
        )
