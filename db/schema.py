"""SQLite table definitions. Call init_db() once at startup."""
import logging

from db.repository import get_connection

logger = logging.getLogger(__name__)

_DDL = [
    """
    CREATE TABLE IF NOT EXISTS buzz_scores (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker           TEXT NOT NULL,
        buzz_score       REAL,
        mention_count    INTEGER,
        avg_sentiment    REAL,
        price            REAL,
        price_change_pct REAL,
        timestamp        DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS mentions (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker       TEXT NOT NULL,
        source       TEXT,
        text_snippet TEXT,
        sentiment    REAL,
        confidence   REAL,
        timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS signals (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker           TEXT NOT NULL,
        signal           TEXT NOT NULL,
        confidence       TEXT NOT NULL,
        sentiment_now    REAL,
        sentiment_before REAL,
        delta            REAL,
        articles_count   INTEGER,
        timestamp        DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """,
]


def init_db():
    """Create all tables if they do not exist. Safe to call multiple times."""
    conn = get_connection()
    cursor = conn.cursor()
    for ddl in _DDL:
        cursor.execute(ddl)
    conn.commit()
    conn.close()
    logger.info("Database initialized.")
