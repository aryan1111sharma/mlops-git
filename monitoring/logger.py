"""Structured JSON logging — replaces basicConfig across the project.

Implementation deferred to final step. Stub only.

Planned:
- Replace all logging.basicConfig calls with a JSON formatter.
- Output: {"timestamp": "...", "level": "INFO", "module": "...", "message": "..."}
- Write to stdout (captured by Cloud Run) and optionally to logs/sentrade.log.
"""
import logging


def setup_logging(level=logging.INFO):
    """Configure structured logging for the entire application.

    Call once at process startup (main entry point or run_pipeline.py).
    """
    raise NotImplementedError("Structured logging not yet implemented.")
