import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_INFERENCE_CONFIG_PATH = Path(__file__).parent.parent / "config" / "inference_config.yaml"


def load_inference_config():
    """Load inference_config.yaml. Returns the full config dict."""
    with open(_INFERENCE_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def classify_signal(sentiment_now, sentiment_before, thresholds):
    """Pure signal classifier. Returns (signal: str, delta: float | None).

    Args:
        sentiment_now: current avg_sentiment for a ticker.
        sentiment_before: sentiment from ~2h ago, or None if no history.
        thresholds: the signal_thresholds section of inference_config.yaml.
    """
    if sentiment_before is None:
        return "HOLD", None

    delta = round(sentiment_now - sentiment_before, 4)

    if delta > thresholds["buy_delta_threshold"] and sentiment_now > thresholds["buy_sentiment_floor"]:
        return "BUY", delta
    elif delta < thresholds["sell_delta_threshold"] and sentiment_now < thresholds["sell_sentiment_ceiling"]:
        return "SELL", delta
    elif abs(delta) > thresholds["watch_delta_threshold"]:
        return "WATCH", delta
    else:
        return "HOLD", delta


def compute_confidence(articles_count):
    """Classify signal confidence based on article volume."""
    if articles_count >= 5:
        return "HIGH"
    elif articles_count >= 2:
        return "MEDIUM"
    else:
        return "LOW"


def generate_signals(buzz_records, history_lookup, cfg=None):
    """Generate trading signals from buzz records.

    Args:
        buzz_records: list of buzz result dicts (output of buzz.compute_buzz_scores).
        history_lookup: dict mapping ticker → prior avg_sentiment (or None).
        cfg: full inference config dict. Loaded from file if None.

    Returns:
        List of signal dicts ready to persist via db.repository.
    """
    if cfg is None:
        cfg = load_inference_config()

    thresholds = cfg["signal_thresholds"]
    signals = []

    for record in buzz_records:
        ticker = record["ticker"]
        sentiment_now = record["avg_sentiment"]
        articles_count = record["mention_count"]
        sentiment_before = history_lookup.get(ticker)

        signal, delta = classify_signal(sentiment_now, sentiment_before, thresholds)
        confidence = compute_confidence(articles_count)

        signals.append({
            "ticker": ticker,
            "signal": signal,
            "confidence": confidence,
            "sentiment_now": round(sentiment_now, 4),
            "sentiment_before": round(sentiment_before, 4) if sentiment_before is not None else None,
            "delta": delta,
            "articles_count": articles_count,
        })

    actionable = [s for s in signals if s["signal"] in ("BUY", "SELL")]
    logger.info(f"Signals: {len(signals)} total | {len(actionable)} actionable (BUY/SELL)")
    return signals
