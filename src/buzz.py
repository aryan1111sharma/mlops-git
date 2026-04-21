import logging

from src.price import get_price_info
from src.sentiment import get_recency_weight, get_sentiment_score

logger = logging.getLogger(__name__)


def compute_buzz_scores(extracted_tickers, indian_tickers=None, cfg=None):
    """Compute a buzz score for each ticker using sentiment and recency weighting.

    Args:
        extracted_tickers: output of extractor.extract_tickers().
        indian_tickers: list of NSE tickers (appended with .NS for yfinance).
        cfg: inference_config dict. If None, uses module defaults.

    Returns:
        List of buzz result dicts, sorted by abs(buzz_score) descending.
    """

    if cfg is None:
        cfg = {}

    amplifier = cfg.get("buzz_formula", {}).get("mention_amplifier", 0.10)
    recency_weights = cfg.get("recency_weights")

    buzz_results = []

    for ticker, data in extracted_tickers.items():
        mention_count = data["mention_count"]
        matched_texts = data["matched_texts"]

        if mention_count == 0:
            continue

        weighted_scores = []
        mention_details = []

        for match in matched_texts:
            text = match["text"]
            timestamp = match["timestamp"]
            source = match["source"]

            sentiment_score = get_sentiment_score(text)
            recency = get_recency_weight(timestamp, weights=recency_weights)
            weighted_scores.append(sentiment_score * recency)

            mention_details.append({
                "ticker": ticker,
                "source": source,
                "text_snippet": text[:200],
                "sentiment": sentiment_score,
                "confidence": abs(sentiment_score),
                "timestamp": timestamp,
            })

        avg_sentiment = (
            round(sum(weighted_scores) / len(weighted_scores), 4)
            if weighted_scores else 0.0
        )

        buzz_score = round(
            mention_count * avg_sentiment * (1 + len(weighted_scores) * amplifier), 4
        )

        price, price_change_pct = get_price_info(ticker, indian_tickers)

        buzz_results.append({
            "ticker": ticker,
            "buzz_score": buzz_score,
            "mention_count": mention_count,
            "avg_sentiment": avg_sentiment,
            "price": price,
            "price_change_pct": price_change_pct,
            "mention_details": mention_details,
        })

    buzz_results.sort(key=lambda x: abs(x["buzz_score"]), reverse=True)
    logger.info(f"Buzz scores computed for {len(buzz_results)} tickers")
    return buzz_results
