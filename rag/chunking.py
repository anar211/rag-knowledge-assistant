"""Structure-aware chunking: keeps Markdown sections together, then packs
paragraphs into chunks of roughly ``size`` characters with ``overlap``."""
from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


@dataclass
class Chunk:
    text: str
    section: str
    index: int


def _sections(text: str) -> list[tuple[str, str]]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    out = []
    if matches[0].start() > 0:
        out.append(("", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(2).strip(), text[m.end():end]))
    return out


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for section, body in _sections(text.replace("\r\n", "\n")):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for para in paragraphs:
            while len(para) > size:  # very long paragraph: hard split
                head, para = para[:size], para[size - overlap:]
                if buf:
                    chunks.append(Chunk(buf, section, len(chunks)))
                    buf = ""
                chunks.append(Chunk(head, section, len(chunks)))
            if buf and len(buf) + len(para) + 2 > size:
                chunks.append(Chunk(buf, section, len(chunks)))
                buf = buf[-overlap:].split(" ", 1)[-1] + "\n\n" + para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf.strip():
            chunks.append(Chunk(buf.strip(), section, len(chunks)))
    return chunks
