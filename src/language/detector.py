import logging
from transformers import pipeline

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_model_name = _config["models"]["language_detection"]["name"]
_supported = set(_config["languages"]["supported"])

_lang_pipeline = None


def _get_pipeline():
    global _lang_pipeline
    if _lang_pipeline is None:
        logger.info("Loading language detection model: %s", _model_name)
        _lang_pipeline = pipeline(
            "text-classification",
            model=_model_name,
            truncation=True,
            device=-1,
        )
    return _lang_pipeline


def detect_language(text: str) -> str:
    try:
        result = _get_pipeline()(text[:512])
        label = result[0]["label"]
        if label in _supported:
            logger.info("Detected language: %s", label)
            return label
        logger.info("Detected %s (unsupported), falling back to en", label)
        return "en"
    except Exception:
        logger.exception("Language detection failed, defaulting to en")
        return "en"
