import logging

import httpx
from bs4 import BeautifulSoup

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_timeout = _config["constraints"]["max_timeout_seconds"]


async def extract_content(articles: list[dict]) -> list[dict]:
    enriched = []
    async with httpx.AsyncClient(follow_redirects=True) as client:
        for article in articles:
            url = article.get("url", "")
            if not url:
                enriched.append(article)
                continue
            try:
                resp = await client.get(url, timeout=_timeout)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")

                # Remove script/style elements
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()

                paragraphs = soup.find_all("p")
                body = " ".join(p.get_text(strip=True) for p in paragraphs)
                content = body[:2000] if body else article.get("description", "")

                enriched.append({**article, "content": content})
            except Exception:
                logger.warning("Failed to scrape %s", url)
                enriched.append({**article, "content": article.get("description", "")})

    return enriched
