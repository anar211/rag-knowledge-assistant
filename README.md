# 📚 RAG Knowledge Assistant

> Ask questions about your company documents. Answers come only from the documents and cite the exact sentences they rely on.
>
> *RAG-ассистент по базе знаний: загружаете документы (MD, TXT, PDF), задаёте вопрос, получаете ответ со ссылками на точные фрагменты источников. FastAPI + PostgreSQL + Redis + Docker.*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-cache-DC382D?logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude_API-citations-D97757)

## Features

- **Upload → chunk → index → ask.** Markdown, text and PDF files via REST API or the built-in web page.
- **Native citations.** Retrieved passages are sent to Claude as `document` blocks with citations enabled, so every answer comes back with the exact source sentences, not "[1]" markers parsed out of free text.
- **Multilingual keyword search.** BM25 retrieval with Russian and English normalisation (`отпуск / отпуска / отпуском`, `policy / policies`). No vector database or second AI provider needed to start.
- **Structure-aware chunking.** Markdown sections stay together; long paragraphs are split with overlap.
- **Production-style setup.** PostgreSQL storage (SQLite for local dev), Redis answer cache keyed by corpus version, duplicate-upload detection by SHA-256, Docker Compose, health check, non-root container, CI with a real PostgreSQL service.
- **Tested without an API key.** A fake Claude client returns citation-shaped responses, so tests and CI run offline.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
      F[File upload<br/>MD / TXT / PDF] --> X[Text extraction] --> CH[Chunking<br/>by section] --> PG[(PostgreSQL<br/>documents, chunks)]
      PG --> IDX[BM25 index<br/>in memory]
    end
    subgraph Ask
      Q[Question] --> R{Redis cache}
      R -- hit --> A[Answer + citations]
      R -- miss --> S[Top-k retrieval] --> C[Claude API<br/>document blocks,<br/>citations enabled] --> A
    end
    IDX --> S
```

| Path | What it does |
|---|---|
| `rag/api.py` | FastAPI app: `/documents`, `/documents/text`, `/search`, `/ask`, `/health`, web page at `/` |
| `rag/service.py` | Orchestration: ingest, index rebuild, retrieval, cache, answer |
| `rag/chunking.py` | Section-aware chunker with overlap |
| `rag/retrieval.py` | BM25 implementation with RU/EN normalisation |
| `rag/answer.py` | Claude call with citation-enabled document blocks |
| `rag/store.py` | SQLAlchemy models (PostgreSQL or SQLite) |
| `rag/cache.py` | Redis cache with in-memory fallback |

## Quick start

### Docker Compose (PostgreSQL + Redis)

```bash
git clone https://github.com/anar211/rag-knowledge-assistant.git
cd rag-knowledge-assistant
export ANTHROPIC_API_KEY=...        # key for the container
docker compose up --build
docker compose exec api python -m rag sample_docs   # index the demo documents
open http://localhost:8000           # web page; API docs at /docs
```

### Local (SQLite, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m rag sample_docs
uvicorn rag.api:app --reload
```

### API

```bash
curl -F "file=@handbook.pdf" localhost:8000/documents
curl -s localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How many vacation days can I carry over?"}'
```

Response shape (field values are illustrative):

```json
{
  "answer": "You can carry over up to 10 unused days ...[1]",
  "citations": [
    {"source": 0, "document": "otpusk-i-bolnichnye", "section": "Перенос отпуска",
     "cited_text": "Неиспользованные дни можно перенести на следующий год, но не более 10 дней."}
  ],
  "retrieved": [{"chunk_id": 7, "document": "otpusk-i-bolnichnye", "section": "Перенос отпуска", "score": 4.21}],
  "stop_reason": "end_turn",
  "latency_ms": 1830,
  "cached": false
}
```

The `sample_docs/` folder holds handbook pages of a **fictional** company, in English and Russian, for trying the service.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-6` | Model ID |
| `RAG_EFFORT` | `low` | Reasoning effort; `low` keeps answers fast for Q&A |
| `DATABASE_URL` | `sqlite:///./rag.db` | Any SQLAlchemy URL, e.g. `postgresql+psycopg://...` |
| `REDIS_URL` | empty | Enables the Redis cache; empty = in-process cache |
| `RAG_TOP_K` | `5` | Passages sent to the model |

The default model requires an organization with 30-day data retention; under zero data retention set `CLAUDE_MODEL=claude-opus-5-5`. Requests opt into server-side refusal fallbacks (`fallbacks="default"`).

## Design notes

- **Why BM25 first?** Handbooks and policies are full of exact terms (per diem, 28 days, EUR). Keyword search is transparent, has no extra infrastructure and is a strong baseline. `BM25Index` sits behind a small interface, so a vector index (e.g. pgvector) can be added and the two rankings fused.
- **Cache invalidation.** The cache key includes a corpus version that changes on every upload or delete, so stale answers are never served after the documents change.
- **Grounding.** The system prompt tells the model to answer only from the documents and to say when the answer is not there. If retrieval finds nothing, the model is not called at all.

## Tests

```bash
pytest -q
ruff check .
```

## License

MIT
