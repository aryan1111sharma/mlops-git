"""End-to-end smoke test for the pipeline with mocked external I/O.

Mocks:
- src.scraper.scrape_all        — returns a fixed article list
- src.sentiment.get_sentiment_score — returns a fixed score (no model needed)
- src.price.get_price_info          — returns dummy price data
- db.repository.*                   — uses a temp SQLite DB via tmp_path fixture

The test exercises: extract → buzz → signal → save → read back.
"""
from datetime import datetime
from unittest.mock import patch

import pytest

# Use datetime.now() so recency weight = 1.0 (articles within last hour).
# Fixed timestamps from 2024 would decay to weight 0.1 and skew avg_sentiment.
_NOW = datetime.now()

_FAKE_ARTICLES = [
    {
        "source": "Test Feed",
        "text": "AAPL hits record high as earnings beat expectations. AAPL rallies.",
        "timestamp": _NOW,
        "url": "https://example.com/1",
    },
    {
        "source": "Test Feed",
        "text": "TSLA falls sharply on delivery miss. TSLA drops 8%.",
        "timestamp": _NOW,
        "url": "https://example.com/2",
    },
]

_WATCHLIST = {
    "indian": [],
    "us": ["AAPL", "TSLA", "NVDA"],
}

_INFERENCE_CFG = {
    "signal_thresholds": {
        "buy_delta_threshold": 0.20,
        "buy_sentiment_floor": 0.60,
        "sell_delta_threshold": -0.20,
        "sell_sentiment_ceiling": 0.40,
        "watch_delta_threshold": 0.05,
    },
    "buzz_formula": {"mention_amplifier": 0.10},
    "recency_weights": {
        "within_1h": 1.0, "within_6h": 0.7, "within_24h": 0.4, "older": 0.1,
    },
}


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    """Point db.repository at a fresh temp SQLite file for test isolation."""
    db_file = str(tmp_path / "test_sentrade.db")

    # Patch the module-level constant directly — get_connection() reads it from
    # the module's __dict__ at call time, so this affects all callers including
    # modules that imported get_connection via 'from db.repository import ...'.
    import db.repository as repo
    monkeypatch.setattr(repo, "DB_PATH", db_file)

    from db.schema import init_db
    init_db()
    return db_file


def test_pipeline_smoke(temp_db):
    """Full pipeline with mocked scraper and FinBERT — verifies data flows end-to-end."""

    with (
        patch("src.buzz.get_sentiment_score", return_value=0.75),
        patch("src.buzz.get_price_info", return_value=(150.0, 1.5)),
    ):
        from db.repository import (
            get_latest_buzz_scores,
            get_latest_signals_per_ticker,
            save_buzz_scores,
            save_signals,
        )
        from src.buzz import compute_buzz_scores
        from src.extractor import extract_tickers
        from src.signals import generate_signals

        # Stage 2: extract
        extracted = extract_tickers(_FAKE_ARTICLES, _WATCHLIST)
        assert "AAPL" in extracted
        assert "TSLA" in extracted
        assert extracted["AAPL"]["mention_count"] == 2

        # Stage 3: score
        buzz = compute_buzz_scores(extracted, indian_tickers=[], cfg=_INFERENCE_CFG)
        assert len(buzz) > 0
        assert all(b["buzz_score"] is not None for b in buzz)

        # Stage 4: signal (no history → all HOLD)
        signals = generate_signals(buzz, history_lookup={}, cfg=_INFERENCE_CFG)
        assert len(signals) == len(buzz)
        assert all(s["signal"] == "HOLD" for s in signals)

        # Persist
        save_buzz_scores(buzz)
        save_signals(signals)

        # Read back
        stored_buzz = get_latest_buzz_scores()
        stored_sigs = get_latest_signals_per_ticker()

        assert len(stored_buzz) >= 2
        assert len(stored_sigs) >= 2

        tickers_in_db = {r["ticker"] for r in stored_buzz}
        assert "AAPL" in tickers_in_db
        assert "TSLA" in tickers_in_db


def test_pipeline_buy_signal_generated(temp_db):
    """Verify a BUY signal is generated when prior sentiment is low and current is high."""

    with (
        patch("src.buzz.get_sentiment_score", return_value=0.85),
        patch("src.buzz.get_price_info", return_value=(200.0, 3.0)),
    ):
        from src.buzz import compute_buzz_scores
        from src.extractor import extract_tickers
        from src.signals import generate_signals

        extracted = extract_tickers(_FAKE_ARTICLES, _WATCHLIST)
        buzz = compute_buzz_scores(extracted, indian_tickers=[], cfg=_INFERENCE_CFG)

        # Simulate AAPL having had low prior sentiment — delta will exceed buy threshold
        history = {b["ticker"]: 0.40 for b in buzz}
        signals = generate_signals(buzz, history_lookup=history, cfg=_INFERENCE_CFG)

        actionable = [s for s in signals if s["signal"] == "BUY"]
        assert len(actionable) > 0, "Expected at least one BUY signal"
