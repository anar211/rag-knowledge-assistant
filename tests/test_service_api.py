from fastapi.testclient import TestClient

from rag.api import create_app


def test_search_finds_the_right_document(service):
    hits = service.search("per diem daily allowance outside the EU")
    assert hits and hits[0]["document"] == "expenses-and-travel"


def test_ask_returns_citations_and_uses_cache(service, fake_client):
    first = service.ask("How much is the internet allowance?")
    assert first["answer"].startswith("Answer from the docs.[1]")
    assert first["citations"][0]["document"] == "remote-work-policy"
    assert first["cached"] is False
    # document blocks are sent with citations enabled
    sent = fake_client.requests[0]["messages"][0]["content"]
    assert sent[0]["type"] == "document" and sent[0]["citations"] == {"enabled": True}
    assert sent[-1] == {"type": "text", "text": "How much is the internet allowance?"}

    second = service.ask("how much is the  INTERNET allowance?")
    assert second["cached"] is True and len(fake_client.requests) == 1


def test_duplicate_upload_is_skipped(service):
    text = "# Note\n\nSame content"
    assert service.ingest("a", text)["created"] is True
    assert service.ingest("b", text)["created"] is False


def test_no_sources_short_circuits(service, fake_client):
    res = service.ask("qwertyuiop asdfgh")
    assert res["stop_reason"] == "no_sources" and fake_client.requests == []


def test_api_end_to_end(service):
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json()["documents"] == 3
        assert "RAG Knowledge Assistant" in client.get("/").text
        faq = ("faq.md", b"# FAQ\n\nThe office cat is Miso.")
        r = client.post("/documents", files={"file": faq})
        assert r.status_code == 201 and r.json()["chunks"] == 1
        assert client.post("/documents", files={"file": ("x.exe", b"bin")}).status_code == 422
        assert client.get("/search", params={"q": "office cat"}).json()[0]["document"] == "faq"
        ans = client.post("/ask", json={"question": "What is the office cat called?"}).json()
        assert ans["citations"][0]["document"] == "faq"
        doc_id = r.json()["id"]
        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert client.delete(f"/documents/{doc_id}").status_code == 404
        assert client.post("/ask", json={"question": "x"}).status_code == 422
