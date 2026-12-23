"""Answer cache: Redis when REDIS_URL is set, otherwise an in-process TTL dict."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any


class AnswerCache:
    def __init__(self, redis_url: str = "", ttl_s: int = 3600):
        self.ttl = ttl_s
        self._mem: dict[str, tuple[float, str]] = {}
        self._redis = None
        if redis_url:
            import redis

            self._redis = redis.Redis.from_url(redis_url, decode_responses=True)

    @staticmethod
    def key(question: str, corpus_version: str, top_k: int) -> str:
        norm = " ".join(question.lower().split())
        raw = f"{corpus_version}|{top_k}|{norm}"
        return "rag:answer:" + hashlib.sha256(raw.encode()).hexdigest()[:32]

    def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            raw = self._redis.get(key)
            return json.loads(raw) if raw else None
        hit = self._mem.get(key)
        if hit and hit[0] > time.monotonic():
            return json.loads(hit[1])
        self._mem.pop(key, None)
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            self._redis.set(key, raw, ex=self.ttl)
        else:
            self._mem[key] = (time.monotonic() + self.ttl, raw)

    def ping(self) -> bool:
        return True if self._redis is None else bool(self._redis.ping())
