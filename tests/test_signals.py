"""Unit tests for src/signals.py — pure functions only, no I/O."""
import pytest

from src.signals import classify_signal, compute_confidence, generate_signals

_THRESHOLDS = {
    "buy_delta_threshold": 0.20,
    "buy_sentiment_floor": 0.60,
    "sell_delta_threshold": -0.20,
    "sell_sentiment_ceiling": 0.40,
    "watch_delta_threshold": 0.05,
}

_INFERENCE_CFG = {"signal_thresholds": _THRESHOLDS}


# ── classify_signal ───────────────────────────────────────────────────────────

def test_buy_signal():
    signal, delta = classify_signal(0.80, 0.50, _THRESHOLDS)
    assert signal == "BUY"
    assert delta == pytest.approx(0.30)


def test_sell_signal():
    signal, delta = classify_signal(0.20, 0.50, _THRESHOLDS)
    assert signal == "SELL"
    assert delta == pytest.approx(-0.30)


def test_watch_signal_positive_delta():
    # delta = 0.08, above watch threshold but below buy threshold
    signal, delta = classify_signal(0.50, 0.42, _THRESHOLDS)
    assert signal == "WATCH"


def test_watch_signal_negative_delta():
    # delta = -0.08, below watch threshold but not severe enough for SELL
    signal, delta = classify_signal(0.50, 0.58, _THRESHOLDS)
    assert signal == "WATCH"


def test_hold_signal_small_delta():
    # delta = 0.02, below watch threshold
    signal, delta = classify_signal(0.50, 0.48, _THRESHOLDS)
    assert signal == "HOLD"


def test_hold_when_no_history():
    signal, delta = classify_signal(0.75, None, _THRESHOLDS)
    assert signal == "HOLD"
    assert delta is None


def test_buy_requires_sentiment_floor():
    # delta > 0.20 but sentiment_now below floor (0.60) — should NOT be BUY
    signal, _ = classify_signal(0.55, 0.30, _THRESHOLDS)
    assert signal != "BUY"


def test_sell_requires_sentiment_ceiling():
    # delta < -0.20 but sentiment_now above ceiling (0.40) — should NOT be SELL
    signal, _ = classify_signal(0.60, 0.90, _THRESHOLDS)
    assert signal != "SELL"


# ── compute_confidence ────────────────────────────────────────────────────────

def test_confidence_high():
    assert compute_confidence(5) == "HIGH"
    assert compute_confidence(10) == "HIGH"


def test_confidence_medium():
    assert compute_confidence(2) == "MEDIUM"
    assert compute_confidence(4) == "MEDIUM"


def test_confidence_low():
    assert compute_confidence(0) == "LOW"
    assert compute_confidence(1) == "LOW"


# ── generate_signals ──────────────────────────────────────────────────────────

def test_generate_signals_basic():
    buzz = [
        {"ticker": "AAPL", "avg_sentiment": 0.80, "mention_count": 6},
        {"ticker": "TSLA", "avg_sentiment": 0.15, "mention_count": 3},
    ]
    history = {"AAPL": 0.50, "TSLA": 0.50}
    signals = generate_signals(buzz, history, cfg=_INFERENCE_CFG)

    assert len(signals) == 2
    aapl = next(s for s in signals if s["ticker"] == "AAPL")
    tsla = next(s for s in signals if s["ticker"] == "TSLA")

    assert aapl["signal"] == "BUY"
    assert aapl["confidence"] == "HIGH"
    assert tsla["signal"] == "SELL"


def test_generate_signals_no_history():
    buzz = [{"ticker": "NVDA", "avg_sentiment": 0.90, "mention_count": 8}]
    history = {}
    signals = generate_signals(buzz, history, cfg=_INFERENCE_CFG)
    assert signals[0]["signal"] == "HOLD"
    assert signals[0]["sentiment_before"] is None


def test_generate_signals_empty_buzz():
    signals = generate_signals([], {}, cfg=_INFERENCE_CFG)
    assert signals == []
