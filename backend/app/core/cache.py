"""Thread-safe TTL + LRU query cache with corpus-version invalidation."""

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(slots=True)
class CachedAnswer:
    """Cached RAG response payload."""

    answer: str
    sources: list
    grounded: bool


class QueryCache:
    """Bounded TTL/LRU cache automatically invalidated on document mutations."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 300.0) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._version = 0
        self._entries: OrderedDict[tuple[object, ...], tuple[float, CachedAnswer]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def version(self) -> int:
        """Current corpus version counter."""
        with self._lock:
            return self._version

    def bump_version(self) -> None:
        """Invalidate all cached entries when indexed documents change."""
        with self._lock:
            self._version += 1
            self._entries.clear()

    def get(self, key: tuple[object, ...]) -> CachedAnswer | None:
        """Fetch a cached entry if present and not expired."""
        if self.max_size <= 0 or self.ttl_seconds <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            versioned_key = (self._version, *key)
            item = self._entries.get(versioned_key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._entries[versioned_key]
                return None
            self._entries.move_to_end(versioned_key)
            return value

    def set(self, key: tuple[object, ...], value: CachedAnswer) -> None:
        """Insert or refresh an entry, evicting the oldest if over capacity."""
        if self.max_size <= 0 or self.ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            versioned_key = (self._version, *key)
            self._entries[versioned_key] = (expires_at, value)
            self._entries.move_to_end(versioned_key)
            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
