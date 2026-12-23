"""Ties storage, retrieval, cache and the LLM together."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict
from typing import Any

from .answer import ClaudeAnswerer
from .cache import AnswerCache
from .chunking import chunk_text
from .config import Settings
from .retrieval import BM25Index
from .store import Store


class RagService:
    def __init__(self, settings: Settings, answerer: Any | None = None,
                 store: Store | None = None, cache: AnswerCache | None = None):
        self.settings = settings
        self.store = store or Store(settings.database_url)
        self.cache = cache or AnswerCache(settings.redis_url, settings.cache_ttl_s)
        self._answerer = answerer
        self._lock = threading.Lock()
        self._index = BM25Index()
        self.corpus_version = "0"
        self.rebuild_index()

    @property
    def answerer(self):
        if self._answerer is None:  # created lazily so the API starts without credentials
            self._answerer = ClaudeAnswerer(self.settings.claude_model, self.settings.rag_effort)
        return self._answerer

    def rebuild_index(self) -> None:
        index = BM25Index()
        chunks = self.store.all_chunks()
        for c in chunks:
            index.add(c.id, f"{c.document.title}\n{c.section}\n{c.text}")
        with self._lock:
            self._index = index
            self.corpus_version = f"{len(chunks)}-{max((c.id for c in chunks), default=0)}"

    def ingest(self, title: str, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("Document is empty.")
        chunks = chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
        doc, created = self.store.add_document(title, text, chunks)
        if created:
            self.rebuild_index()
        return {"id": doc.id, "title": doc.title, "chunks": len(chunks), "created": created}

    def delete(self, doc_id: int) -> bool:
        ok = self.store.delete_document(doc_id)
        if ok:
            self.rebuild_index()
        return ok

    def search(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        k = k or self.settings.rag_top_k
        with self._lock:
            hits = self._index.search(query, k)
        rows = self.store.get_chunks([h.doc_id for h in hits])
        out = []
        for h in hits:
            row = rows.get(h.doc_id)
            if row is None:
                continue
            out.append({"chunk_id": h.doc_id, "score": round(h.score, 3),
                        "document": row.document.title, "document_id": row.document_id,
                        "section": row.section, "text": row.text})
        return out

    def ask(self, question: str, k: int | None = None) -> dict[str, Any]:
        k = k or self.settings.rag_top_k
        key = self.cache.key(question, self.corpus_version, k)
        if cached := self.cache.get(key):
            return {**cached, "cached": True}

        started = time.perf_counter()
        hits = self.search(question, k)
        sources = [{"title": f"{h['document']} — {h['section']}".strip(" —"), "text": h["text"]}
                   for h in hits]
        answer = self.answerer.answer(question, sources)
        result = {
            "question": question,
            "answer": answer.text,
            "citations": [
                {**asdict(c), "document": hits[c.source]["document"],
                 "section": hits[c.source]["section"], "chunk_id": hits[c.source]["chunk_id"]}
                for c in answer.citations if c.source < len(hits)
            ],
            "retrieved": [{k_: h[k_] for k_ in ("chunk_id", "document", "section", "score")}
                          for h in hits],
            "stop_reason": answer.stop_reason,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "cached": False,
        }
        if answer.stop_reason not in {"refusal", "no_sources"}:
            self.cache.set(key, result)
        return result
