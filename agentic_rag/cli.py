"""Command line for ingest, ask, eval, the API, and the UI."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from agentic_rag.config import ROOT
from agentic_rag.evaluate import run_evaluation
from agentic_rag.service import get_service


def _print_answer(answer) -> None:
    print(answer.text)
    print(f"\nRoute: {answer.route}  grounded: {answer.support:.0%}  {answer.elapsed_ms} ms")
    if answer.citations:
        print("\nCitations:")
        for citation in answer.citations:
            print(f"  [{citation.n}] {citation.name} · {citation.heading}")
            print(f"      {citation.excerpt}")
    if answer.steps:
        print("\nAgent trace:")
        for step in answer.steps:
            print(f"  {step.name}: {step.detail}")


def cmd_ingest(args: argparse.Namespace) -> int:
    service = get_service()
    target = Path(args.path)
    results = service.ingest_dir(target) if target.is_dir() else [service.ingest_file(target)]
    if not results:
        print(f"No supported documents in {target}")
        return 1
    for result in results:
        print(f"{result.status:12} {result.chunks:3} chunks  {result.name}")
    stats = service.stats()
    print(f"\nIndex: {stats['documents']} documents, {stats['chunks']} chunks")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    answer = get_service().ask(args.question, args.session)
    _print_answer(answer)
    return 0


def cmd_eval(_: argparse.Namespace) -> int:
    service = get_service()
    if service.stats()["documents"] == 0:
        print("Index is empty. Ingest documents before evaluation.")
        return 1
    report = run_evaluation(service)
    for row in report["cases"]:
        status = "PASS" if row["answer_hit"] and row["source_recall"] == 1 else "FAIL"
        print(
            f"{status} {row['id']:12} recall={row['source_recall']:.2f} "
            f"grounded={row['support']:.0%} sources={','.join(row['sources']) or '-'}"
        )
        if status == "FAIL":
            print(f"     {row['text']}")
    print(
        f"\nanswer_accuracy={report['answer_accuracy']:.2f} "
        f"source_recall={report['source_recall']:.2f}"
    )
    passed = report["answer_accuracy"] == 1 and report["source_recall"] == 1
    return 0 if passed else 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("agentic_rag.api:app", host=args.host, port=args.port, reload=False)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    app = ROOT / "ui" / "app.py"
    env = os.environ.copy()
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) if not current else str(ROOT) + os.pathsep + current
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.headless",
        "true",
        "--server.port",
        str(args.port),
    ]
    return subprocess.call(command, cwd=ROOT, env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentic_rag",
        description="Local agentic RAG over your documents.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Index a file or directory")
    ingest.add_argument("path", type=Path)
    ingest.set_defaults(func=cmd_ingest)

    ask = commands.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--session", default="cli")
    ask.set_defaults(func=cmd_ask)

    evaluate = commands.add_parser("eval", help="Run the gold-question suite")
    evaluate.set_defaults(func=cmd_eval)

    serve = commands.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    ui = commands.add_parser("ui", help="Start the Streamlit app")
    ui.add_argument("--port", type=int, default=8501)
    ui.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    return args.func(args)
