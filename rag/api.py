"""HTTP API. Run: `uvicorn rag.api:app --reload`, docs at /docs."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .loaders import UnsupportedFileError, extract_text
from .service import RagService

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class TextDocument(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1)


def create_app(service: RagService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag = service or RagService(get_settings())
        yield

    app = FastAPI(title="RAG Knowledge Assistant", version="0.1.0", lifespan=lifespan,
                  description="Ask questions about your documents; answers cite their sources.")

    def rag() -> RagService:
        return app.state.rag

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(rag().store.list_documents()),
                "cache": rag().cache.ping()}

    @app.post("/documents", status_code=201)
    async def upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 10 MB.")
        try:
            text = extract_text(file.filename or "upload.txt", data)
            return await run_in_threadpool(rag().ingest, Path(file.filename or "upload").stem, text)
        except (UnsupportedFileError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/documents/text", status_code=201)
    async def add_text(doc: TextDocument):
        return await run_in_threadpool(rag().ingest, doc.title, doc.text)

    @app.get("/documents")
    def list_docs():
        return [{"id": d.id, "title": d.title, "chunks": n, "created_at": d.created_at}
                for d, n in rag().store.list_documents()]

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_doc(doc_id: int):
        if not rag().delete(doc_id):
            raise HTTPException(404, "Document not found.")

    @app.get("/search")
    def search(q: str, k: int = 5):
        return rag().search(q, k)

    @app.post("/ask")
    async def ask(req: AskRequest):
        return await run_in_threadpool(rag().ask, req.question, req.top_k)

    return app


app = create_app()
