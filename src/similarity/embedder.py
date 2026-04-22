import logging
from sentence_transformers import SentenceTransformer, util

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_model_name = _config["models"]["embeddings"]["name"]

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", _model_name)
        _model = SentenceTransformer(_model_name, device="cpu")
    return _model


def compute_similarity(claim: str, documents: list[dict]) -> list[dict]:
    model = _get_model()
    contents = [d.get("content", d.get("description", "")) for d in documents]
    contents = [c for c in contents if c]

    if not contents:
        logger.warning("No content to compare for similarity")
        return [{"score": 0.0, "text": ""} for _ in documents]

    claim_embedding = model.encode(f"query: {claim}", convert_to_tensor=True)
    doc_embeddings = model.encode(
        [f"passage: {c[:512]}" for c in contents], convert_to_tensor=True
    )

    scores = util.cos_sim(claim_embedding, doc_embeddings)[0]

    results = []
    for i, doc in enumerate(documents):
        score = float(scores[i]) if i < len(scores) else 0.0
        results.append({
            "score": round(score, 4),
            "text": contents[i][:200] if i < len(contents) else "",
        })

    return results
