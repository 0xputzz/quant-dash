import time
from typing import Any, Dict
from collections import OrderedDict


class SimpleCache:
    def __init__(self, max_size: int = 200, ttl: int = 30):
        self._cache: OrderedDict = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl

    def get(self, key: str) -> Any:
        if key not in self._cache:
            return None
        entry = self._cache[key]
        if time.time() - entry["timestamp"] > self._ttl:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return entry["value"]

    def set(self, key: str, value: Any):
        if key in self._cache:
            del self._cache[key]
        elif len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)
        self._cache[key] = {"value": value, "timestamp": time.time()}

    def clear(self):
        self._cache.clear()

    def cleanup(self):
        now = time.time()
        expired = [k for k, v in self._cache.items() if now - v["timestamp"] > self._ttl]
        for k in expired:
            del self._cache[k]


_cache = SimpleCache()


def cache_get(key: str) -> Any:
    return _cache.get(key)


def cache_set(key: str, value: Any):
    _cache.set(key, value)