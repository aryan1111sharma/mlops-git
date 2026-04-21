"""Drift detection using Evidently — detects shifts in sentiment score distribution.

Implementation deferred to final step. Stub only.

Planned:
- Compare current window's avg_sentiment distribution against a reference window.
- Generate an Evidently DataDriftReport saved to monitoring/reports/.
- Trigger a Telegram alert if drift is detected above threshold.
"""


def compute_drift_report(reference_df, current_df, output_path=None):
    """Generate an Evidently drift report comparing reference vs. current sentiment.

    Args:
        reference_df: pandas DataFrame with historical sentiment scores.
        current_df:   pandas DataFrame with current window sentiment scores.
        output_path:  path to save HTML report (optional).

    Returns:
        dict with drift detected flag and per-column drift scores.
    """
    raise NotImplementedError("Evidently drift detection not yet implemented.")
