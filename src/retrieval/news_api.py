import logging
import os
from urllib.parse import quote_plus

import httpx

from src.utils.config_loader import load_config
from src.utils.cache import get_cache, set_cache

logger = logging.getLogger(__name__)

_config = load_config()
_sources = _config["data_sources"]
_max_articles = _config["constraints"]["max_articles"]
_timeout = _config["constraints"]["max_timeout_seconds"]
_trusted_domains = set(_sources["trusted_domains"])


def _is_trusted(url: str) -> bool:
    if not url:
        return False
    return any(domain in url for domain in _trusted_domains)


def _keyword_match(article: dict, query: str) -> bool:
    """Check if any significant query word appears in article title/description."""
    query_words = {w.lower() for w in query.split() if len(w) > 3}
    text = f"{article.get('title', '')} {article.get('description', '')}".lower()
    return any(word in text for word in query_words)


async def _fetch_knowivate(query: str, client: httpx.AsyncClient) -> list[dict]:
    """Primary API — Knowivate (free, no auth, Indian news focused).

    Returns latest Indian news from /api/latest.
    Since there is no search endpoint, we fetch latest articles
    and filter locally by keyword relevance.
    """
    endpoint = _sources["primary_news_api"]["endpoint"]
    try:
        resp = await client.get(endpoint, timeout=_timeout)
        resp.raise_for_status()
        data = resp.json()

        if not data.get("success"):
            logger.warning("Knowivate returned success=false")
            return []

        raw_articles = data.get("news", [])
        parsed = [
            {
                "title": a.get("title", ""),
                "url": a.get("url", ""),
                "description": a.get("description", ""),
                "source": a.get("source", {}).get("name", ""),
                "published_at": a.get("publishedAt", ""),
            }
            for a in raw_articles
        ]

        # Filter by keyword relevance to the claim
        relevant = [a for a in parsed if _keyword_match(a, query)]
        if relevant:
            logger.info("Knowivate: %d/%d articles matched query keywords", len(relevant), len(parsed))
            return relevant[:_max_articles]

        # If no keyword match, return top articles as general context
        logger.info("Knowivate: no keyword match, returning latest %d articles", _max_articles)
        return parsed[:_max_articles]

    except Exception:
        logger.warning("Knowivate API failed", exc_info=True)
        return []


async def _fetch_newsdata(query: str, client: httpx.AsyncClient) -> list[dict]:
    """Backup API — NewsData.io (search-capable, key required)."""
    api_key = os.environ.get("NEWSDATA_API_KEY", "")
    if not api_key:
        logger.warning("NEWSDATA_API_KEY not set, skipping NewsData.io")
        return []
    endpoint = _sources["backup_news_api"]["endpoint"]
    try:
        resp = await client.get(
            endpoint,
            params={"apikey": api_key, "q": query, "language": "en", "country": "in"},
            timeout=_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        return [
            {
                "title": a.get("title", ""),
                "url": a.get("link", ""),
                "description": a.get("description", ""),
                "source": a.get("source_id", ""),
                "published_at": a.get("pubDate", ""),
            }
            for a in results[:_max_articles]
        ]
    except Exception:
        logger.warning("NewsData.io API failed", exc_info=True)
        return []


async def _fetch_gnews(query: str, client: httpx.AsyncClient) -> list[dict]:
    """Fallback API — GNews (search-capable, key required)."""
    api_key = os.environ.get("GNEWS_API_KEY", "")
    if not api_key:
        logger.warning("GNEWS_API_KEY not set, skipping GNews")
        return []
    endpoint = _sources["fallback_news_api"]["endpoint"]
    try:
        resp = await client.get(
            endpoint,
            params={"token": api_key, "q": query, "max": _max_articles, "lang": "en", "country": "in"},
            timeout=_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        articles = data.get("articles", [])
        return [
            {
                "title": a.get("title", ""),
                "url": a.get("url", ""),
                "description": a.get("description", ""),
                "source": a.get("source", {}).get("name", ""),
                "published_at": a.get("publishedAt", ""),
            }
            for a in articles[:_max_articles]
        ]
    except Exception:
        logger.warning("GNews API failed", exc_info=True)
        return []


async def search_news(query: str) -> list[dict]:
    cache_key = f"news:{query[:100]}"
    cached = get_cache(cache_key)
    if cached is not None:
        logger.info("News cache hit for query")
        return cached

    async with httpx.AsyncClient() as client:
        # Fallback chain: Knowivate (free) -> NewsData.io -> GNews
        for fetcher in [_fetch_knowivate, _fetch_newsdata, _fetch_gnews]:
            articles = await fetcher(query, client)
            if articles:
                logger.info("Got %d articles from %s", len(articles), fetcher.__name__)
                set_cache(cache_key, articles)
                return articles

    logger.warning("All news APIs returned empty results")
    return []


def filter_trusted_sources(articles: list[dict]) -> list[dict]:
    trusted = [a for a in articles if _is_trusted(a.get("url", ""))]
    if trusted:
        return trusted
    logger.info("No trusted sources found, returning all articles")
    return articles
