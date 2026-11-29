"""Query response cache backed by Redis with automatic in-memory fallback."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any


class QueryCache:
    """Cache layer supporting Redis when configured and an in-memory TTL store otherwise."""

    def __init__(self, redis_url: str = "", ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._memory: dict[str, tuple[float, str]] = {}
        self._redis = None
        if redis_url:
            try:
                import redis  # type: ignore[import-untyped]

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.0)
                client.ping()
                self._redis = client
            except (ImportError, OSError, TimeoutError):
                self._redis = None

    @staticmethod
    def _make_key(query: str, top_k: int) -> str:
        normalized = f"{query.strip().lower()}::{top_k}"
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
        return f"rag:query:{digest}"

    def get(self, query: str, top_k: int) -> dict[str, Any] | None:
        """Fetch cached payload if present and unexpired."""
        key = self._make_key(query, top_k)
        if self._redis is not None:
            raw = self._redis.get(key)
            return json.loads(raw) if raw else None

        entry = self._memory.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.monotonic() > expires_at:
            self._memory.pop(key, None)
            return None
        return json.loads(raw)

    def set(self, query: str, top_k: int, payload: dict[str, Any]) -> None:
        """Store serialized payload with configured TTL."""
        key = self._make_key(query, top_k)
        raw = json.dumps(payload)
        if self._redis is not None:
            self._redis.setex(key, self._ttl, raw)
            return
        self._memory[key] = (time.monotonic() + self._ttl, raw)

    def clear(self) -> None:
        """Clear in-memory cache entries."""
        self._memory.clear()
