import logging
from transformers import pipeline

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_model_name = _config["models"]["classification"]["name"]

_classifier = None


def _get_pipeline():
    global _classifier
    if _classifier is None:
        logger.info("Loading classification model: %s", _model_name)
        _classifier = pipeline(
            "zero-shot-classification",
            model=_model_name,
            device=-1,
        )
    return _classifier


def classify_claim(text: str) -> dict:
    try:
        pipe = _get_pipeline()
        result = pipe(
            text[:512],
            candidate_labels=["real news", "fake news"],
            hypothesis_template="This is {}.",
        )
        label = result["labels"][0]
        scores = dict(zip(result["labels"], [round(s, 4) for s in result["scores"]]))
        return {"label": label, "scores": scores}
    except Exception:
        logger.exception("Classification failed")
        return {"label": "real news", "scores": {"real news": 0.5, "fake news": 0.5}}
