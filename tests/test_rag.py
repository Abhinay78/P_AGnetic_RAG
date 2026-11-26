from fastapi.testclient import TestClient

from agentic_rag.agent import parse_planner_output
from agentic_rag.api import app
from agentic_rag.evaluate import run_evaluation
from agentic_rag.ingest import chunk_document


def test_chunker_keeps_headings_and_overlap():
    text = "# Doc\n\n## Alpha\n\nAlpha has several widgets.\n\n## Beta\n\nBeta has several gadgets.\n"
    chunks = chunk_document(
        document_id="doc123456789",
        name="doc.md",
        source="doc.md",
        title="Doc",
        text=text,
        words=120,
        overlap=24,
    )
    assert [chunk.heading for chunk in chunks] == ["Alpha", "Beta"]
    assert "widgets" in chunks[0].text
    assert "Doc" in chunks[0].search_text

    long_text = " ".join(f"w{index}" for index in range(300))
    parts = chunk_document(
        document_id="doc123456789",
        name="long.md",
        source="long.md",
        title="Long",
        text=long_text,
        words=120,
        overlap=24,
    )
    assert len(parts) >= 2
    first = parts[0].text.split()
    second = parts[1].text.split()
    assert first[-1] in second


def test_parser_reads_planner_json():
    plan = parse_planner_output(
        'Note {"action":"search","queries":["routing table"],"reason":"need it"}'
    )
    assert plan is not None
    assert plan.action == "search"
    assert plan.queries == ["routing table"]
    assert parse_planner_output("no json here") is None
    assert parse_planner_output('{"action":"search","queries":[]}') is None


def test_greeting_and_empty_index(svc):
    greeting = svc.ask("hello")
    assert greeting.route == "greeting"
    assert greeting.citations == []
    with __import__("pytest").raises(ValueError):
        svc.ask("   ")
    empty = svc.ask("Where is the warehouse?")
    assert "index is empty" in empty.text.lower()


def test_price_compare_and_multihop(svc):
    svc.ingest_dir(svc.settings.sample_dir)

    price = svc.ask(
        "What is the monthly price of Aurora Search on the Growth plan?",
        session_id="price",
    )
    assert "$49 per month" in price.text
    assert "products.md" in {item.name for item in price.citations}

    compared = svc.ask(
        "Compare Growth and Enterprise support response times",
        session_id="compare",
    )
    assert "8 business hours" in compared.text
    assert "1 hour" in compared.text
    assert compared.route == "compare"

    owner = svc.ask(
        "Which team owns the component that failed in the March 2024 outage?",
        session_id="owner",
    )
    trace = " ".join(step.detail for step in owner.steps)
    assert "who owns the Query Gateway" in trace
    assert "The Search team owns the Query Gateway." in owner.text
    assert {item.name for item in owner.citations} >= {"incident-2024.md", "architecture.md"}


def test_followup_uses_memory_and_unknown_abstains(svc):
    svc.ingest_dir(svc.settings.sample_dir)
    first = svc.ask("How long does Northwind retain customer event data?", session_id="mem")
    assert "18 months" in first.text
    follow = svc.ask("Does that apply to Harbor BI?", session_id="mem")
    assert "18 months" in follow.text
    assert "Harbor BI" in follow.text
    assert follow.rewritten != follow.question

    fresh = svc.ask("Does that apply to Harbor BI?", session_id="fresh")
    assert "18 months" not in fresh.text

    unknown = svc.ask("Who won the 1998 world cup?", session_id="unknown")
    assert "could not find" in unknown.text.lower()
    assert unknown.citations == []


def test_reingest_skips_and_replaces(svc):
    first = svc.ingest_dir(svc.settings.sample_dir)
    second = svc.ingest_dir(svc.settings.sample_dir)
    assert first and all(item.status == "skipped" for item in second)
    assert svc.stats()["chunks"] == sum(item.chunks for item in first)

    svc.ingest_text("note.txt", "note.txt", "Note", "The launch code name is Silver Kite.")
    found = svc.ask("What is the launch code name?", session_id="note-a")
    assert "Silver Kite" in found.text
    svc.ingest_text("note.txt", "note.txt", "Note", "The launch code name is Blue Heron.")
    replaced = svc.ask("What is the launch code name?", session_id="note-b")
    assert "Blue Heron" in replaced.text
    assert "Silver Kite" not in replaced.text

    document_id = next(doc["id"] for doc in svc.list_documents() if doc["name"] == "note.txt")
    assert svc.delete_document(document_id)
    assert all(doc["name"] != "note.txt" for doc in svc.list_documents())


def test_evaluation_suite(svc):
    svc.ingest_dir(svc.settings.sample_dir)
    report = run_evaluation(svc)
    assert report["answer_accuracy"] == 1, report
    assert report["source_recall"] == 1, report


def test_api_upload_and_chat(svc):
    svc.ingest_dir(svc.settings.sample_dir)
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["documents"] >= 1

    uploaded = client.post(
        "/documents",
        files=[("files", ("note.txt", b"The launch code name is Silver Kite.", "text/plain"))],
    )
    assert uploaded.status_code == 200
    assert uploaded.json()["results"][0]["status"] == "indexed"

    answer = client.post(
        "/chat",
        json={"question": "What is the launch code name?", "session_id": "api"},
    )
    assert answer.status_code == 200
    assert "Silver Kite" in answer.json()["text"]

    empty = client.post("/chat", json={"question": "   "})
    assert empty.status_code == 400

    missing = client.delete("/documents/does-not-exist")
    assert missing.status_code == 404
