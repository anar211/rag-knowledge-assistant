"""Turn uploaded files into plain text."""
from __future__ import annotations

import io
from pathlib import Path

SUPPORTED = {".txt", ".md", ".markdown", ".pdf"}


class UnsupportedFileError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedFileError(f"Unsupported file type '{suffix}'. Use: {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(f"## Page {i}\n\n{p}" for i, p in enumerate(pages, 1) if p)
    return data.decode("utf-8", errors="replace")
