from cachetools import TTLCache

_cache = TTLCache(maxsize=256, ttl=300)


def get_cache(key: str):
    return _cache.get(key)


def set_cache(key: str, value):
    _cache[key] = value
