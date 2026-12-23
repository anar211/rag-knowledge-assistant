"""Okapi BM25 keyword retrieval with light multilingual normalisation.

Embedding-free retrieval keeps the service self-contained (no vector DB, no
second model provider) and works well for policy/handbook style documents with
exact terms. The ``Retriever`` interface makes it easy to add a vector index
later and fuse the two rankings.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[\w]+", re.U)
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "by",
    "with", "what", "how", "do", "does", "i", "we", "you", "it", "can", "my", "our",
    "и", "в", "во", "на", "с", "по", "к", "о", "об", "а", "но", "что", "как", "это", "для",
    "не", "ли", "из", "у", "я", "мы", "вы",
}
# crude suffix stripping, enough to match "отпуск/отпуска/отпуском", "policy/policies"
_RU_SUFFIXES = sorted(["ами", "ями", "ов", "ев", "ом", "ем", "ах", "ях", "ой", "ей", "ый",
                       "ий", "ая", "ое", "ые", "а", "я", "у", "ю", "е", "ы", "и", "о"],
                      key=len, reverse=True)


def _stem_latin(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    for suf in ("ing", "ed"):
        if len(t) - len(suf) >= 3 and t.endswith(suf):
            t = t[: -len(suf)]
            break
    if len(t) > 3 and t[-1] in "ey":
        t = t[:-1] + ("i" if t[-1] == "y" else "")
    return t


def normalize(token: str) -> str:
    token = token.lower().replace("ё", "е")
    if token.isascii():
        return _stem_latin(token)
    for suf in _RU_SUFFIXES:
        if len(token) - len(suf) >= 3 and token.endswith(suf):
            return token[: -len(suf)]
    return token


def tokenize(text: str) -> list[str]:
    return [normalize(t) for t in _TOKEN.findall(text) if t.lower() not in _STOP]


@dataclass
class Hit:
    doc_id: int
    score: float


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[int] = []
        self.tfs: list[Counter] = []
        self.lengths: list[int] = []
        self.df: Counter = Counter()

    def add(self, doc_id: int, text: str) -> None:
        tokens = tokenize(text)
        tf = Counter(tokens)
        self.ids.append(doc_id)
        self.tfs.append(tf)
        self.lengths.append(len(tokens))
        self.df.update(tf.keys())

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.ids:
            return []
        n = len(self.ids)
        avg = sum(self.lengths) / n or 1.0
        q_terms = set(tokenize(query))
        hits = []
        for i, tf in enumerate(self.tfs):
            score = 0.0
            for term in q_terms:
                f = tf.get(term)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg)
                score += idf * f * (self.k1 + 1) / denom
            if score > 0:
                hits.append(Hit(self.ids[i], score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
