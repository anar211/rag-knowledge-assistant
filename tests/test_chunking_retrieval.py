from rag.chunking import chunk_text
from rag.retrieval import BM25Index, normalize, tokenize


def test_chunks_keep_sections_and_respect_size():
    text = "# A\n\n" + "\n\n".join(["word " * 60] * 6) + "\n\n# B\n\nshort"
    chunks = chunk_text(text, size=500, overlap=80)
    assert {c.section for c in chunks} == {"A", "B"}
    assert all(len(c.text) <= 600 for c in chunks)
    assert chunks[-1].text == "short"


def test_long_paragraph_is_split():
    chunks = chunk_text("x" * 2500, size=1000, overlap=100)
    assert len(chunks) == 3


def test_normalize_handles_inflections():
    assert normalize("отпуска") == normalize("отпуск") == normalize("отпуском")
    assert normalize("allowances") == normalize("allowance")
    assert normalize("policies") == normalize("policy")
    assert normalize("booking") == normalize("booked") == normalize("book")
    assert "the" not in tokenize("the remote policy")


def test_bm25_ranks_relevant_document_first():
    idx = BM25Index()
    idx.add(1, "internet allowance 40 EUR per month for remote employees")
    idx.add(2, "daily allowance for business trips inside the EU")
    idx.add(3, "Ежегодный отпуск 28 календарных дней")
    assert idx.search("monthly internet allowance")[0].doc_id == 1
    assert idx.search("сколько дней отпуска")[0].doc_id == 3
    assert idx.search("nothing matches zzz") == []
