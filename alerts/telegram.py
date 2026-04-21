import logging
import os
from datetime import datetime

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# Read from environment; fail loudly if missing when alerts are attempted.
_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def _credentials_available():
    if not _BOT_TOKEN or not _CHAT_ID:
        logger.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set — skipping alert.")
        return False
    return True


def send_message(text):
    """Send a raw HTML message to the configured Telegram chat."""
    if not _credentials_available():
        return
    try:
        url = f"https://api.telegram.org/bot{_BOT_TOKEN}/sendMessage"
        response = requests.post(
            url,
            json={"chat_id": _CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        if response.status_code != 200:
            logger.error(f"Telegram error {response.status_code}: {response.text}")
    except Exception as e:
        logger.error(f"Failed to send Telegram message: {e}")


# ── Formatters ────────────────────────────────────────────────────────────────

def _sentiment_label(score):
    if score is None:
        return "Neutral"
    if score > 0.2:
        return "Positive"
    if score < -0.2:
        return "Negative"
    return "Neutral"


def _price_change_str(change_pct):
    if change_pct is None:
        return "N/A"
    arrow = "📈" if change_pct >= 0 else "📉"
    sign = "+" if change_pct >= 0 else ""
    return f"{arrow} {sign}{change_pct}%"


def _delta_str(delta):
    if delta is None:
        return "N/A"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{round(delta, 2)}"


# ── Alert types ───────────────────────────────────────────────────────────────

def send_signal_alerts(signals):
    """Send BUY/SELL signal alerts (primary alert mechanism)."""
    if not _credentials_available():
        return

    actionable = [s for s in signals if s["signal"] in ("BUY", "SELL")]
    if not actionable:
        logger.info("No BUY/SELL signals — no alert sent.")
        return

    now = datetime.now().strftime("%I:%M %p IST")
    lines = [f"<b>🚨 SenTrade Signal Alert</b>\n<i>{now}</i>\n"]

    for s in actionable[:5]:
        emoji = "🟢" if s["signal"] == "BUY" else "🔴"
        lines.append(
            f"{emoji} <b>{s['signal']} — {s['ticker']}</b>\n"
            f"   Sentiment Δ: {_delta_str(s['delta'])} | Confidence: <b>{s['confidence']}</b>\n"
            f"   Score: {s['sentiment_now']} | Articles: {s['articles_count']}\n"
        )

    lines.append("⚡ Powered by SenTrade Signal Engine")
    send_message("\n".join(lines))


def send_buzz_alert(buzz_results, threshold=1.5, min_mentions=2):
    """Legacy buzz threshold alert."""
    if not _credentials_available():
        return

    triggered = [
        r for r in buzz_results
        if abs(r["buzz_score"]) >= threshold and r["mention_count"] >= min_mentions
    ]
    if not triggered:
        logger.info("No tickers crossed buzz threshold — no alert sent.")
        return

    now = datetime.now().strftime("%I:%M %p IST")
    lines = [f"<b>🔥 SenTrade Buzz Alert</b>\n<i>{now}</i>\n"]

    for i, r in enumerate(triggered[:5], 1):
        lines.append(
            f"{i}. <b>{r['ticker']}</b>\n"
            f"   Buzz: {round(r['buzz_score'], 2)} | {_price_change_str(r['price_change_pct'])}\n"
            f"   Sentiment: {_sentiment_label(r['avg_sentiment'])} | Mentions: {r['mention_count']}\n"
        )

    send_message("\n".join(lines))


def send_morning_digest(buzz_results):
    """Daily digest of top 5 tickers."""
    if not _credentials_available():
        return
    if not buzz_results:
        return

    today = datetime.now().strftime("%d %b %Y")
    lines = [f"<b>☀️ SenTrade Morning Digest — {today}</b>\n"]

    for i, r in enumerate(buzz_results[:5], 1):
        lines.append(
            f"{i}. <b>{r['ticker']}</b>\n"
            f"   Buzz: {round(r['buzz_score'], 2)} | {_price_change_str(r['price_change_pct'])}\n"
            f"   Sentiment: {_sentiment_label(r['avg_sentiment'])} | Mentions: {r['mention_count']}\n"
        )

    lines.append("Have a great trading day! 📊")
    send_message("\n".join(lines))
