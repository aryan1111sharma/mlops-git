"""Pipeline run metrics collection — latency, article volume, signal counts.

Implementation deferred to final step. Stub only.

Planned:
- Expose Prometheus metrics via prometheus_client.
- Track: pipeline_run_duration_seconds, articles_scraped_total,
  buzz_scores_computed_total, signals_generated_total (by type).
"""


def record_pipeline_run(duration_secs, articles_count, buzz_count, signals_by_type):
    """Record metrics for one completed pipeline run.

    Args:
        duration_secs:   wall-clock time for the full run.
        articles_count:  total articles scraped.
        buzz_count:      number of tickers with a buzz score.
        signals_by_type: dict like {'BUY': 2, 'SELL': 1, 'WATCH': 3, 'HOLD': 19}.
    """
    raise NotImplementedError("Metrics collection not yet implemented.")
