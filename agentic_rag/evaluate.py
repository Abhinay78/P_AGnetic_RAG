"""Gold-question checks for source recall and answer text."""

from __future__ import annotations

import json
from pathlib import Path


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_evaluation(service, cases: list[dict] | None = None) -> dict:
    selected = cases if cases is not None else load_cases(service.settings.eval_path)
    rows = []
    for case in selected:
        answer = service.ask(case["question"], session_id=f"eval-{case['id']}")
        names = {citation.name for citation in answer.citations}
        expected = set(case.get("expect_sources") or [])
        recall = 1.0 if not expected else len(expected & names) / len(expected)
        fragments = case.get("expect_text") or []
        answer_hit = all(fragment.lower() in answer.text.lower() for fragment in fragments)
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "source_recall": recall,
                "answer_hit": answer_hit,
                "support": answer.support,
                "sources": sorted(names),
                "text": answer.text,
                "route": answer.route,
            }
        )
    count = len(rows) or 1
    return {
        "count": len(rows),
        "source_recall": sum(row["source_recall"] for row in rows) / count,
        "answer_accuracy": sum(1.0 if row["answer_hit"] else 0.0 for row in rows) / count,
        "mean_support": sum(row["support"] for row in rows) / count,
        "cases": rows,
    }
