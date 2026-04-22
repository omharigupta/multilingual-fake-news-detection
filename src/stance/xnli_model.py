import logging
from transformers import pipeline

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_model_name = _config["models"]["stance_detection"]["name"]

_nli_pipeline = None


def _get_pipeline():
    global _nli_pipeline
    if _nli_pipeline is None:
        logger.info("Loading stance detection model: %s", _model_name)
        _nli_pipeline = pipeline(
            "zero-shot-classification",
            model=_model_name,
            device=-1,
        )
    return _nli_pipeline


def detect_stance(claim: str, documents: list[dict]) -> list[dict]:
    pipe = _get_pipeline()
    results = []

    for doc in documents:
        content = doc.get("content", doc.get("description", ""))
        if not content:
            results.append({"label": "neutral", "scores": {}})
            continue

        try:
            # Use NLI: premise = evidence, hypothesis = claim
            combined = f"{content[:512]} </s></s> {claim[:256]}"
            output = pipe(
                combined,
                candidate_labels=["support", "contradict", "neutral"],
                hypothesis_template="This text {} the claim.",
            )
            label = output["labels"][0]
            scores = dict(zip(output["labels"], [round(s, 4) for s in output["scores"]]))
            results.append({"label": label, "scores": scores})
        except Exception:
            logger.exception("Stance detection failed for a document")
            results.append({"label": "neutral", "scores": {}})

    return results
