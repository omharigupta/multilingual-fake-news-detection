import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from src.language.detector import detect_language
from src.retrieval.news_api import search_news, filter_trusted_sources
from src.retrieval.scraper import extract_content
from src.similarity.embedder import compute_similarity
from src.stance.xnli_model import detect_stance
from src.classification.zero_shot import classify_claim
from src.scoring.credibility import compute_credibility
from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_max_workers = _config["performance"]["max_workers"]
_executor = ThreadPoolExecutor(max_workers=_max_workers)


async def _run_in_executor(func, *args):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, func, *args)


async def process(text: str) -> dict:
    logger.info("Processing claim: %s", text[:100])

    # Step 1: Language detection (CPU-bound, run in thread)
    language = await _run_in_executor(detect_language, text)
    logger.info("Language: %s", language)

    # Step 2: Search for related news articles (async I/O)
    articles = await search_news(text)
    if not articles:
        logger.warning("No articles found, returning low-confidence result")
        classification = await _run_in_executor(classify_claim, text)
        return {
            "prediction": "FAKE" if classification["label"] == "fake news" else "REAL",
            "confidence": classification["scores"].get(classification["label"], 0.5),
            "evidence": [],
            "explanation": "No corroborating news articles found. Result based on classification only.",
            "language": language,
        }

    # Step 3: Filter trusted sources
    filtered = filter_trusted_sources(articles)
    logger.info("Filtered to %d articles", len(filtered))

    # Step 4: Extract content from articles (async I/O)
    documents = await extract_content(filtered)

    # Step 5, 6, 7: Run similarity, stance, classification in parallel (CPU-bound)
    similarity_future = _run_in_executor(compute_similarity, text, documents)
    stance_future = _run_in_executor(detect_stance, text, documents)
    classification_future = _run_in_executor(classify_claim, text)

    similarity_results, stance_results, classification_result = await asyncio.gather(
        similarity_future, stance_future, classification_future
    )

    # Step 8: Compute credibility score
    credibility = await _run_in_executor(
        compute_credibility, similarity_results, stance_results, classification_result
    )

    # Step 9: Build evidence list
    evidence = []
    for i, doc in enumerate(documents):
        entry = {
            "title": doc.get("title", ""),
            "url": doc.get("url", ""),
            "similarity": similarity_results[i]["score"] if i < len(similarity_results) else 0,
            "stance": stance_results[i]["label"] if i < len(stance_results) else "neutral",
        }
        evidence.append(entry)

    return {
        "prediction": credibility["prediction"],
        "confidence": credibility["confidence"],
        "evidence": evidence,
        "explanation": credibility["explanation"],
        "language": language,
        "details": credibility.get("details", {}),
    }
