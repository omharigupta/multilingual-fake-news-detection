import logging
from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

_config = load_config()
_weights = _config["scoring"]["weights"]


def compute_credibility(
    similarity_results: list[dict],
    stance_results: list[dict],
    classification_result: dict,
) -> dict:
    # --- Similarity score (avg of top similarities) ---
    sim_scores = [r["score"] for r in similarity_results if r.get("score")]
    avg_similarity = sum(sim_scores) / len(sim_scores) if sim_scores else 0.5

    # --- Stance score ---
    support_count = sum(1 for r in stance_results if r.get("label") == "support")
    contradict_count = sum(1 for r in stance_results if r.get("label") == "contradict")
    total_stance = len(stance_results) or 1

    if contradict_count > support_count:
        stance_score = contradict_count / total_stance
        stance_direction = "fake"
    elif support_count > contradict_count:
        stance_score = support_count / total_stance
        stance_direction = "real"
    else:
        stance_score = 0.5
        stance_direction = "neutral"

    # --- Classification score ---
    cls_scores = classification_result.get("scores", {})
    fake_score = cls_scores.get("fake news", 0.5)
    real_score = cls_scores.get("real news", 0.5)

    # --- Weighted combination ---
    # Higher = more likely REAL
    w_stance = _weights["stance"]
    w_sim = _weights["similarity"]
    w_cls = _weights["classification"]

    real_signal = 0.0
    if stance_direction == "real":
        real_signal += w_stance * stance_score
    elif stance_direction == "fake":
        real_signal += w_stance * (1 - stance_score)
    else:
        real_signal += w_stance * 0.5

    real_signal += w_sim * avg_similarity
    real_signal += w_cls * real_score

    confidence = round(abs(real_signal - 0.5) * 2, 4)  # 0 to 1
    prediction = "REAL" if real_signal >= 0.5 else "FAKE"

    explanation_parts = []
    if stance_direction == "fake":
        explanation_parts.append(f"Evidence contradicts the claim ({contradict_count}/{total_stance} sources)")
    elif stance_direction == "real":
        explanation_parts.append(f"Evidence supports the claim ({support_count}/{total_stance} sources)")
    else:
        explanation_parts.append("Evidence is inconclusive")

    explanation_parts.append(f"Average similarity to related news: {avg_similarity:.2f}")
    explanation_parts.append(f"Zero-shot classification: real={real_score:.2f}, fake={fake_score:.2f}")

    return {
        "prediction": prediction,
        "confidence": round(real_signal, 4),
        "explanation": ". ".join(explanation_parts),
        "details": {
            "avg_similarity": round(avg_similarity, 4),
            "stance_direction": stance_direction,
            "stance_score": round(stance_score, 4),
            "classification": cls_scores,
            "weighted_real_signal": round(real_signal, 4),
        },
    }
