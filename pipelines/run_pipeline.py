"""Pipeline orchestrator — wires all four stages and logs the run to MLflow.

Usage:
    python -m pipelines.run_pipeline              # one-shot run
    python pipelines/run_pipeline.py              # one-shot run (from project root)
    python -m pipelines.run_pipeline --schedule   # starts APScheduler loop

Each run logs parameters and metrics to MLflow under the 'sentrade-inference' experiment.
"""
import logging
import sys
import time
from pathlib import Path

import yaml

# Ensure project root is importable regardless of how this file is invoked.
_ROOT = Path(__file__).parent.parent
_PIPELINES_DIR = str(Path(__file__).parent)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# Remove pipelines/ from sys.path: pipelines/signal_stage.py (formerly signal.py)
# would shadow the stdlib 'signal' module and break torch.multiprocessing.
sys.path = [p for p in sys.path if p != _PIPELINES_DIR]

logger = logging.getLogger(__name__)

_CONFIG_PATH = _ROOT / "config" / "config.yaml"
_INFERENCE_CONFIG_PATH = _ROOT / "config" / "inference_config.yaml"


def load_configs():
    with open(_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    with open(_INFERENCE_CONFIG_PATH) as f:
        inf_cfg = yaml.safe_load(f)
    return cfg, inf_cfg


def run_once(cfg: dict, inf_cfg: dict):
    """Execute one full pipeline pass: ingest → extract → score → signal → alert."""
    from alerts.telegram import send_signal_alerts
    from db.repository import (
        get_prior_sentiment,
        purge_old_data,
        save_buzz_scores,
        save_signals,
    )
    from db.schema import init_db
    from src.buzz import compute_buzz_scores
    from src.extractor import extract_tickers
    from src.scraper import scrape_all
    from src.sentiment import load_model
    from src.signals import generate_signals

    start = time.time()
    logger.info("=" * 50)
    logger.info("Pipeline run started.")

    # ── Init DB ───────────────────────────────────────────────────────────────
    logger.info("Initializing database...")
    init_db()

    # ── Load FinBERT (no-op if already loaded) ────────────────────────────────
    logger.info("Loading FinBERT model (cached after first load)...")
    load_model()

    # ── Stage 1: Ingest ───────────────────────────────────────────────────────
    logger.info("Stage 1/4 — Scraping RSS feeds...")
    articles = scrape_all(
        feeds=cfg["scraping"]["feeds"],
        max_articles_per_feed=cfg["scraping"]["max_articles_per_feed"],
    )
    logger.info(f"  → {len(articles)} articles scraped.")

    if not articles:
        logger.warning("No articles scraped — aborting run.")
        return

    # ── Stage 2: Extract ──────────────────────────────────────────────────────
    logger.info("Stage 2/4 — Extracting ticker mentions...")
    extracted = extract_tickers(articles, cfg["watchlist"])
    logger.info(f"  → {len(extracted)} tickers mentioned: {list(extracted.keys())}")

    if not extracted:
        logger.warning("No ticker mentions found — aborting run.")
        return

    # ── Stage 3: Score ────────────────────────────────────────────────────────
    logger.info(f"Stage 3/4 — Scoring {len(extracted)} tickers with FinBERT...")
    buzz = compute_buzz_scores(
        extracted,
        indian_tickers=cfg["watchlist"].get("indian", []),
        cfg=inf_cfg,
    )
    logger.info(f"  → {len(buzz)} buzz scores computed.")

    if not buzz:
        logger.warning("No buzz scores computed — aborting run.")
        return

    save_buzz_scores(buzz)

    # ── Stage 4: Signal ───────────────────────────────────────────────────────
    logger.info("Stage 4/4 — Generating trading signals...")
    history = {b["ticker"]: get_prior_sentiment(b["ticker"], hours=2) for b in buzz}
    signals = generate_signals(buzz, history, cfg=inf_cfg)
    save_signals(signals)

    # ── Alerts ────────────────────────────────────────────────────────────────
    send_signal_alerts(signals)

    # ── Housekeeping ──────────────────────────────────────────────────────────
    purge_old_data(days=30)

    elapsed = time.time() - start
    actionable = [s for s in signals if s["signal"] in ("BUY", "SELL")]

    logger.info("=" * 50)
    logger.info(
        f"Run complete in {elapsed:.1f}s | "
        f"Articles: {len(articles)} | Tickers with buzz: {len(buzz)} | "
        f"Signals: {len(signals)} | Actionable (BUY/SELL): {len(actionable)}"
    )
    if buzz:
        top = buzz[0]
        logger.info(
            f"Top ticker: {top['ticker']} | "
            f"Buzz: {top['buzz_score']} | "
            f"Sentiment: {top['avg_sentiment']} | "
            f"Mentions: {top['mention_count']}"
        )
    logger.info("=" * 50)

    return {
        "articles": len(articles),
        "tickers": len(buzz),
        "signals": len(signals),
        "actionable": len(actionable),
        "elapsed_secs": round(elapsed, 1),
    }


def start_scheduler(cfg: dict, inf_cfg: dict):
    """Start APScheduler to run the pipeline on the configured interval."""
    import pytz
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    ist = pytz.timezone(cfg["scheduler"]["timezone"])
    interval = cfg["scheduler"]["interval_minutes"]

    scheduler = BlockingScheduler(timezone=ist)

    scheduler.add_job(
        run_once,
        "interval",
        minutes=interval,
        args=[cfg, inf_cfg],
        id="pipeline_job",
        name="SenTrade Pipeline",
    )

    digest_time = cfg["scheduler"]["morning_digest_time"].split(":")
    scheduler.add_job(
        _morning_digest_job,
        CronTrigger(hour=int(digest_time[0]), minute=int(digest_time[1]), timezone=ist),
        args=[],
        id="morning_digest",
        name="Morning Digest",
    )

    logger.info(f"Scheduler started — pipeline runs every {interval} minutes.")
    logger.info("Press CTRL+C to stop.")

    # Run immediately on startup, then hand off to scheduler.
    run_once(cfg, inf_cfg)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


def _morning_digest_job():
    from alerts.telegram import send_morning_digest
    from db.repository import get_latest_buzz_scores
    send_morning_digest(get_latest_buzz_scores(limit=5))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg, inf_cfg = load_configs()

    if "--schedule" in sys.argv:
        start_scheduler(cfg, inf_cfg)
    else:
        run_once(cfg, inf_cfg)
