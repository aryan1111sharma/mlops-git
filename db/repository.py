"""All database I/O in one place. No raw SQL outside this module."""
import logging
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# Explicit adapter/converter so Python 3.12+ doesn't emit DeprecationWarning
# about the default datetime adapter.
sqlite3.register_adapter(datetime, lambda d: d.isoformat())
sqlite3.register_converter("DATETIME", lambda b: datetime.fromisoformat(b.decode()))

# Override via SENTRADE_DB_PATH env var (required for Docker / Cloud Run).
DB_PATH = os.getenv(
    "SENTRADE_DB_PATH",
    str(Path(__file__).parent.parent / "data" / "sentrade.db"),
)


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    return conn


# ── Writes ────────────────────────────────────────────────────────────────────

def save_buzz_scores(buzz_results):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.now()

    for result in buzz_results:
        cursor.execute(
            """
            INSERT INTO buzz_scores
                (ticker, buzz_score, mention_count, avg_sentiment,
                 price, price_change_pct, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["ticker"], result["buzz_score"], result["mention_count"],
                result["avg_sentiment"], result["price"], result["price_change_pct"], now,
            ),
        )
        for mention in result.get("mention_details", []):
            cursor.execute(
                """
                INSERT INTO mentions
                    (ticker, source, text_snippet, sentiment, confidence, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    mention["ticker"], mention["source"], mention["text_snippet"],
                    mention["sentiment"], mention["confidence"], mention["timestamp"],
                ),
            )

    conn.commit()
    conn.close()
    logger.info(f"Saved {len(buzz_results)} buzz scores.")


def save_signals(signals):
    conn = get_connection()
    cursor = conn.cursor()
    now = datetime.now()

    for s in signals:
        cursor.execute(
            """
            INSERT INTO signals
                (ticker, signal, confidence, sentiment_now, sentiment_before,
                 delta, articles_count, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s["ticker"], s["signal"], s["confidence"],
                s["sentiment_now"], s["sentiment_before"],
                s["delta"], s["articles_count"], now,
            ),
        )

    conn.commit()
    conn.close()
    logger.info(f"Saved {len(signals)} signals.")


# ── Reads ─────────────────────────────────────────────────────────────────────

def get_latest_buzz_scores(limit=25):
    """Most recent buzz score row per ticker."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            SELECT ticker, buzz_score, mention_count, avg_sentiment,
                   price, price_change_pct, timestamp
            FROM buzz_scores
            WHERE timestamp = (
                SELECT MAX(timestamp) FROM buzz_scores b2
                WHERE b2.ticker = buzz_scores.ticker
            )
            ORDER BY ABS(buzz_score) DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"get_latest_buzz_scores failed: {e}")
        return []
    finally:
        conn.close()


def get_buzz_history(ticker, hours=24):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        since = datetime.now() - timedelta(hours=hours)
        cursor.execute(
            """
            SELECT ticker, buzz_score, mention_count, avg_sentiment, timestamp
            FROM buzz_scores
            WHERE ticker = ? AND timestamp >= ?
            ORDER BY timestamp ASC
            """,
            (ticker, since),
        )
        return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"get_buzz_history failed: {e}")
        return []
    finally:
        conn.close()


def get_recent_mentions(limit=50):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            SELECT ticker, source, text_snippet, sentiment, confidence, timestamp
            FROM mentions
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"get_recent_mentions failed: {e}")
        return []
    finally:
        conn.close()


def get_latest_signals(limit=50):
    """All signals ordered by recency."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            SELECT ticker, signal, confidence, sentiment_now, sentiment_before,
                   delta, articles_count, timestamp
            FROM signals
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"get_latest_signals failed: {e}")
        return []
    finally:
        conn.close()


def get_latest_signals_per_ticker():
    """One signal row per ticker — the most recent."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            SELECT ticker, signal, confidence, sentiment_now, sentiment_before,
                   delta, articles_count, timestamp
            FROM signals
            WHERE timestamp = (
                SELECT MAX(timestamp) FROM signals s2
                WHERE s2.ticker = signals.ticker
            )
            ORDER BY
                CASE signal
                    WHEN 'BUY'   THEN 1
                    WHEN 'SELL'  THEN 2
                    WHEN 'WATCH' THEN 3
                    ELSE 4
                END,
                ABS(COALESCE(delta, 0)) DESC
            """
        )
        return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.warning(f"get_latest_signals_per_ticker failed: {e}")
        return []
    finally:
        conn.close()


def get_prior_sentiment(ticker, hours=2):
    """Return the avg_sentiment from ~N hours ago, or None."""
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cutoff = datetime.now() - timedelta(hours=hours)
        cursor.execute(
            """
            SELECT avg_sentiment FROM buzz_scores
            WHERE ticker = ? AND timestamp <= ?
            ORDER BY timestamp DESC
            LIMIT 1
            """,
            (ticker, cutoff),
        )
        row = cursor.fetchone()
        return row[0] if row else None
    except Exception as e:
        logger.warning(f"get_prior_sentiment failed: {e}")
        return None
    finally:
        conn.close()


def get_alerts_today():
    conn = get_connection()
    cursor = conn.cursor()
    try:
        today = datetime.now().date()
        cursor.execute(
            """
            SELECT COUNT(DISTINCT ticker) FROM buzz_scores
            WHERE DATE(timestamp) = ? AND ABS(buzz_score) >= 1.5
            """,
            (str(today),),
        )
        return cursor.fetchone()[0]
    except Exception as e:
        logger.warning(f"get_alerts_today failed: {e}")
        return 0
    finally:
        conn.close()


def purge_old_data(days=30):
    conn = get_connection()
    cursor = conn.cursor()
    cutoff = datetime.now() - timedelta(days=days)
    cursor.execute("DELETE FROM buzz_scores WHERE timestamp < ?", (cutoff,))
    cursor.execute("DELETE FROM mentions   WHERE timestamp < ?", (cutoff,))
    cursor.execute("DELETE FROM signals    WHERE timestamp < ?", (cutoff,))
    conn.commit()
    conn.close()
    logger.info(f"Purged data older than {days} days.")
