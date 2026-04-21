import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Loaded once at startup via load_model(); shared across the process.
_finbert_pipeline = None


def load_model():
    """Load FinBERT into the module-level singleton. Call once at startup."""
    global _finbert_pipeline
    try:
        from transformers import pipeline
        logger.info("Loading FinBERT — this may take a few minutes on first run...")
        _finbert_pipeline = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None,
        )
        logger.info("FinBERT loaded.")
    except Exception as e:
        logger.error(f"Failed to load FinBERT: {e}")
        _finbert_pipeline = None


def get_sentiment_score(text):
    """Score a single text string. Returns a weighted float in [-1, +1]."""
    if _finbert_pipeline is None:
        return 0.0
    try:
        results = _finbert_pipeline(text, truncation=True, max_length=512)
        scores = results[0] if isinstance(results[0], list) else results

        score = 0.0
        for item in scores:
            label = item["label"].lower()
            confidence = item["score"]
            if label == "positive":
                score += confidence
            elif label == "negative":
                score -= confidence
        return round(score, 4)

    except Exception as e:
        logger.warning(f"Sentiment scoring failed: {e}")
        return 0.0


def get_recency_weight(timestamp, weights=None):
    """Return a decay multiplier based on article age.

    weights: dict from inference_config recency_weights section.
             Falls back to hardcoded defaults if not provided.
    """
    if weights is None:
        weights = {"within_1h": 1.0, "within_6h": 0.7, "within_24h": 0.4, "older": 0.1}

    age = datetime.now() - timestamp
    if age <= timedelta(hours=1):
        return weights["within_1h"]
    elif age <= timedelta(hours=6):
        return weights["within_6h"]
    elif age <= timedelta(hours=24):
        return weights["within_24h"]
    else:
        return weights["older"]
