"""Document and chunk storage (SQLite locally, PostgreSQL in Docker)."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    chunks: Mapped[list[ChunkRow]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="ChunkRow.position")


class ChunkRow(Base):
    __tablename__ = "chunks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"),
                                             index=True)
    position: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(String(300), default="")
    text: Mapped[str] = mapped_column(Text)
    document: Mapped[Document] = relationship(back_populates="chunks")


class Store:
    def __init__(self, database_url: str):
        kwargs = {"connect_args": {"check_same_thread": False}} if database_url.startswith(
            "sqlite") else {"pool_pre_ping": True}
        self.engine = create_engine(database_url, **kwargs)
        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    @staticmethod
    def fingerprint(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def add_document(self, title: str, text: str, chunks: list) -> tuple[Document, bool]:
        """Insert a document with its chunks. Returns (document, created)."""
        digest = self.fingerprint(text)
        with self.session() as s:
            existing = s.scalar(select(Document).where(Document.sha256 == digest))
            if existing:
                return existing, False
            doc = Document(title=title, sha256=digest)
            doc.chunks = [ChunkRow(position=c.index, section=c.section, text=c.text)
                          for c in chunks]
            s.add(doc)
            s.commit()
            return doc, True

    def list_documents(self) -> list[tuple[Document, int]]:
        with self.session() as s:
            docs = s.scalars(select(Document).order_by(Document.id)).all()
            return [(d, len(d.chunks)) for d in docs]

    def delete_document(self, doc_id: int) -> bool:
        with self.session() as s:
            doc = s.get(Document, doc_id)
            if not doc:
                return False
            s.delete(doc)
            s.commit()
            return True

    def all_chunks(self) -> list[ChunkRow]:
        with self.session() as s:
            rows = s.scalars(select(ChunkRow).order_by(ChunkRow.id)).all()
            for r in rows:
                _ = r.document.title  # load before the session closes
            return list(rows)

    def get_chunks(self, ids: list[int]) -> dict[int, ChunkRow]:
        with self.session() as s:
            rows = s.scalars(select(ChunkRow).where(ChunkRow.id.in_(ids))).all()
            for r in rows:
                _ = r.document.title
            return {r.id: r for r in rows}
