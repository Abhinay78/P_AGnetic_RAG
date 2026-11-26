"""Streamlit console for the local agentic RAG application."""

from __future__ import annotations

import hashlib
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from agentic_rag.evaluate import load_cases, run_evaluation
from agentic_rag.service import get_service


def _plain(text: str) -> str:
    return text.replace("$", r"\$")


def _ask(service, question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Searching, reading evidence, and checking the draft..."):
        answer = service.ask(question, st.session_state.session_id)
    payload = answer.to_dict()
    payload["role"] = "assistant"
    payload["content"] = answer.text
    st.session_state.messages.append(payload)


def main() -> None:
    st.set_page_config(page_title="Agentic RAG", page_icon="◉", layout="wide")
    service = get_service()
    loaded = service.ensure_sample()
    if loaded:
        st.toast(f"Indexed {len(loaded)} sample documents.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    stats = service.stats()
    with st.sidebar:
        st.header("Corpus")
        st.caption(
            f"{stats['documents']} documents · {stats['chunks']} chunks · "
            f"{stats['embedder']} · {stats['llm_provider']} answers"
        )
        uploads = st.file_uploader(
            "Add .txt, .md, or .pdf files",
            type=["txt", "md", "markdown", "pdf"],
            accept_multiple_files=True,
        )
        if uploads:
            token = tuple(
                (upload.name, hashlib.sha256(upload.getvalue()).hexdigest())
                for upload in uploads
            )
            if token != st.session_state.get("ingested_token"):
                for upload in uploads:
                    service.ingest_bytes(upload.name, upload.getvalue())
                st.session_state.ingested_token = token
                st.rerun()
        if st.button("Reload sample corpus", use_container_width=True):
            service.ingest_dir(service.settings.sample_dir)
            st.rerun()
        if st.button("Clear index", use_container_width=True):
            service.clear()
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
        st.divider()
        documents = service.list_documents()
        if not documents:
            st.write("No documents indexed.")
        for document in documents:
            left, right = st.columns([4, 1])
            left.write(f"**{document['name']}**  \n{document['chunks']} chunks")
            if right.button("✕", key=f"del-{document['id']}"):
                service.delete_document(document["id"])
                st.rerun()

    st.title("Agentic RAG")
    st.caption(
        "Hybrid search, a multi-step agent, and cited answers. "
        "Questions stay on this machine unless you set LLM_PROVIDER=openai."
    )

    cases = load_cases(service.settings.eval_path)
    st.write("Try a question")
    columns = st.columns(len(cases))
    for column, case in zip(columns, cases):
        if column.button(case["id"].replace("-", " "), use_container_width=True):
            st.session_state.pending = case["question"]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(_plain(message["content"]))
            if message["role"] != "assistant":
                continue
            st.caption(
                f"Route {message.get('route', '-')} · "
                f"grounded {message.get('support', 0):.0%} · "
                f"{message.get('elapsed_ms', 0)} ms"
            )
            if message.get("rewritten") and message["rewritten"] != message.get("question"):
                st.caption(f"Interpreted as: {message['rewritten']}")
            for citation in message.get("citations") or []:
                with st.expander(f"[{citation['n']}] {citation['name']} · {citation['heading']}"):
                    st.write(_plain(citation["excerpt"]))
            if message.get("steps"):
                with st.expander("Agent trace"):
                    for step in message["steps"]:
                        st.markdown(f"**{step['name']}** — {_plain(step['detail'])}")

    typed = st.chat_input("Ask about the indexed documents")
    question = typed or st.session_state.pop("pending", None)
    if question:
        _ask(service, question)
        st.rerun()

    with st.expander("Run the evaluation suite"):
        if st.button("Evaluate indexed documents"):
            report = run_evaluation(service)
            st.write(
                f"Answer accuracy {report['answer_accuracy']:.0%} · "
                f"source recall {report['source_recall']:.0%} · "
                f"mean groundedness {report['mean_support']:.0%}"
            )
            st.dataframe(
                [
                    {
                        "id": row["id"],
                        "pass": row["answer_hit"] and row["source_recall"] == 1,
                        "recall": row["source_recall"],
                        "sources": ", ".join(row["sources"]),
                    }
                    for row in report["cases"]
                ],
                use_container_width=True,
            )


main()
