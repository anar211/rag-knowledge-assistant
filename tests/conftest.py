from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.cache import AnswerCache
from rag.config import Settings
from rag.service import RagService
from rag.store import Store

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


class FakeAnthropic:
    """Returns a reply that cites the first document; records requests."""

    def __init__(self):
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        first_doc = kwargs["messages"][0]["content"][0]["source"]["data"]
        cite = SimpleNamespace(type="char_location", document_index=0,
                               cited_text=first_doc[:60], start_char_index=0, end_char_index=60)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="Answer from the docs.", citations=[cite]),
                     SimpleNamespace(type="text", text=" Extra context.", citations=None)],
        )


@pytest.fixture
def fake_client():
    return FakeAnthropic()


@pytest.fixture
def service(tmp_path, fake_client):
    from rag.answer import ClaudeAnswerer

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}", redis_url="")
    svc = RagService(settings, answerer=ClaudeAnswerer("claude-opus-5-6", client=fake_client),
                     store=Store(settings.database_url), cache=AnswerCache())
    for path in sorted(SAMPLES.glob("*.md")):
        if path.name != "README.md":  # noqa: SIM102
            svc.ingest(path.stem, path.read_text(encoding="utf-8"))
    return svc
