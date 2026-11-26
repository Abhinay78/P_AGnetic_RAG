# Agentic RAG

A local retrieval-augmented agent. It indexes your documents, decides what to search, follows multi-hop questions, and answers with citations. The default setup does not call an external model.

## What it does

- Indexes Markdown, text, and PDF files, split on headings with overlap.
- Retrieves with BM25 plus hashing vectors (or optional sentence-transformer embeddings), fused with reciprocal rank fusion, then reranked and diversified with MMR.
- Runs an agent loop: route the question, rewrite follow-ups from the conversation, search, take a second hop when a question asks who owns something that failed, then check that the draft is grounded in the retrieved text.
- Quotes source sentences offline, or calls any OpenAI-compatible chat API when you turn that on.
- Keeps session memory, a gold-question eval, a CLI, an HTTP API, and a Streamlit UI.

```mermaid
flowchart LR
  question[Question] --> agent[Agent loop]
  agent --> retrieve[Hybrid retrieve]
  retrieve --> agent
  agent --> answer[Cited answer]
```

## Run it

From the project directory, with the existing virtual environment:

```powershell
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python -m agentic_rag ingest data\sample
.\venv\Scripts\python -m agentic_rag ask "Which team owns the component that failed in the March 2024 outage?"
.\venv\Scripts\python -m agentic_rag eval
.\venv\Scripts\python -m agentic_rag ui
```

The UI loads the sample corpus the first time the index is empty. The API is:

```powershell
.\venv\Scripts\python -m agentic_rag serve
```

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Index stats |
| GET | `/documents` | Indexed files |
| POST | `/documents` | Multipart upload |
| POST | `/documents/text` | JSON `{"name","text"}` |
| DELETE | `/documents/{id}` | Remove one file |
| POST | `/chat` | `{"question","session_id"}` |
| POST | `/eval` | Gold-question report |

## Use a generative model

Copy `.env.example` to `.env` or set the variables in the shell. Any OpenAI-compatible server works, including Ollama:

```powershell
$env:LLM_PROVIDER = "openai"
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_API_KEY = "ollama"
$env:LLM_MODEL = "llama3.2"
```

If that call fails, the app falls back to the extractive answerer. Set `EMBEDDING_BACKEND=sentence-transformers` only after installing `sentence-transformers`. Changing the embedding backend requires deleting `storage/` and ingesting again.

## Sample questions

The files in `data/sample` are a small Northwind product corpus used by `data/eval/questions.json`.

- What is the monthly price of Aurora Search on the Growth plan?
- Compare Growth and Enterprise support response times.
- Which team owns the component that failed in the March 2024 outage?
- How long does Northwind retain customer event data?
- Does that apply to Harbor BI?

## Tests

```powershell
.\venv\Scripts\python -m pytest
```
