"""Generate a grounded answer with Claude's native citations.

Each retrieved chunk is sent as its own ``document`` content block with
citations enabled. Claude's reply then comes back as text blocks whose
``citations`` point at the exact sentences it relied on, so the API returns
verifiable sources instead of us parsing "[1]" markers out of free text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SYSTEM = """You answer questions using only the provided documents.
- If the documents do not contain the answer, say so plainly and suggest what to look for.
- Be concise: a direct answer first, then short supporting details.
- Answer in the language of the question."""

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Citation:
    source: int          # index into the sources list
    cited_text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    stop_reason: str = ""


def build_content(question: str, sources: list[dict[str, str]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": s["text"]},
            "title": s["title"],
            "citations": {"enabled": True},
        }
        for s in sources
    ]
    blocks.append({"type": "text", "text": question})
    return blocks


class ClaudeAnswerer:
    def __init__(self, model: str, effort: str = "low", client: Any | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.model, self.effort = client, model, effort

    def answer(self, question: str, sources: list[dict[str, str]]) -> Answer:
        if not sources:
            return Answer("I couldn't find anything about this in the uploaded documents.",
                          stop_reason="no_sources")
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": build_content(question, sources)}],
            output_config={"effort": self.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            return Answer("The model declined to answer this question.", stop_reason="refusal")

        parts: list[str] = []
        citations: list[Citation] = []
        seen: dict[int, int] = {}
        for block in response.content:
            if getattr(block, "type", "") != "text":
                continue
            marks = []
            for c in getattr(block, "citations", None) or []:
                idx = getattr(c, "document_index", None)
                if idx is None:
                    continue
                if idx not in seen:
                    seen[idx] = len(seen) + 1
                    citations.append(Citation(idx, c.cited_text.strip()))
                marks.append(seen[idx])
            suffix = "".join(f"[{m}]" for m in dict.fromkeys(marks))
            parts.append(block.text + suffix)
        return Answer("".join(parts).strip(), citations, response.stop_reason)
