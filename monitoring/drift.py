"""Drift detection using Evidently 0.4.33.

Compares a reference buzz_scores snapshot against a synthetic (or live) current
snapshot to detect shifts in mention_count, avg_sentiment, and buzz_score.

Usage:
    python monitoring/drift.py
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

BUZZ_SCORES_PATH = _ROOT / "data" / "processed" / "buzz_scores.parquet"
REPORTS_DIR = _ROOT / "monitoring" / "reports"

DRIFT_COLUMNS = ["mention_count", "avg_sentiment", "buzz_score"]

# Seed for reproducible synthetic snapshots
_RNG = np.random.default_rng(42)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_reference() -> pd.DataFrame:
    """Load buzz_scores.parquet and return a clean DataFrame for drift analysis."""
    df = pd.read_parquet(BUZZ_SCORES_PATH)
    cols = ["ticker", "mention_count", "avg_sentiment", "buzz_score"]
    available = [c for c in cols if c in df.columns]
    ref = df[available].copy()
    ref["mention_count"] = ref["mention_count"].astype(float)
    ref["avg_sentiment"] = ref["avg_sentiment"].astype(float)
    ref["buzz_score"] = ref["buzz_score"].astype(float)
    return ref


# ── Synthetic current-snapshot generator ─────────────────────────────────────

def simulate_current_snapshot(reference_df: pd.DataFrame, drift_type: str) -> pd.DataFrame:
    """Generate a synthetic 'current' snapshot with configurable drift.

    Args:
        reference_df: the reference DataFrame produced by load_reference().
        drift_type:
            "no_drift"        — copy of reference with tiny Gaussian noise.
            "sentiment_drift" — avg_sentiment shifted by -0.3 (market downturn).
            "volume_drift"    — mention_count scaled by random 0.5–2.0 factor.

    Returns:
        DataFrame with the same schema as reference_df.
    """
    cur = reference_df.copy()
    n = len(cur)

    if drift_type == "no_drift":
        cur["avg_sentiment"] += _RNG.normal(0, 0.01, n)
        cur["mention_count"] += _RNG.normal(0, 0.1, n)
        cur["buzz_score"] += _RNG.normal(0, 0.01, n)

    elif drift_type == "sentiment_drift":
        # Simulate a broad market downturn — sentiment drops uniformly by 0.3
        cur["avg_sentiment"] = cur["avg_sentiment"] - 0.3 + _RNG.normal(0, 0.02, n)
        cur["buzz_score"] = cur["buzz_score"] * 0.6 + _RNG.normal(0, 0.05, n)
        cur["mention_count"] += _RNG.normal(0, 0.1, n)

    elif drift_type == "volume_drift":
        # Simulate a news-volume surge — mention counts scale up or down randomly
        scale = _RNG.uniform(0.5, 2.0, n)
        cur["mention_count"] = cur["mention_count"] * scale
        cur["buzz_score"] = cur["buzz_score"] * scale + _RNG.normal(0, 0.05, n)
        cur["avg_sentiment"] += _RNG.normal(0, 0.01, n)

    else:
        raise ValueError(f"Unknown drift_type: {drift_type!r}. "
                         "Use 'no_drift', 'sentiment_drift', or 'volume_drift'.")

    cur["mention_count"] = cur["mention_count"].clip(lower=0.0)
    return cur


# ── Report generation ─────────────────────────────────────────────────────────

def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    report_name: str,
) -> dict:
    """Run an Evidently DataDriftPreset report and persist HTML + JSON.

    Args:
        reference_df: reference DataFrame (same schema as load_reference()).
        current_df:   current DataFrame to compare against reference.
        report_name:  base name for output files (no extension).

    Returns:
        dict with keys:
            report_name, drift_detected (bool), drifted_columns (int),
            total_columns (int), per_column (list of per-column summaries).
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_numeric = reference_df[DRIFT_COLUMNS].astype(float)
    cur_numeric = current_df[DRIFT_COLUMNS].astype(float)

    # Wasserstein distance is scale-sensitive but threshold-stable at small n (5 rows).
    # KS test is underpowered with n=5 (p-values unreliable); Wasserstein distance
    # gives clean separation: no_drift < 0.10, real drift scenarios > 0.35.
    report = Report(metrics=[DataDriftPreset(
        columns=DRIFT_COLUMNS,
        num_stattest="wasserstein",
        num_stattest_threshold=0.15,
    )])
    report.run(reference_data=ref_numeric, current_data=cur_numeric)

    # ── Persist HTML ──────────────────────────────────────────────────────────
    html_path = REPORTS_DIR / f"{report_name}.html"
    report.save_html(str(html_path))

    # ── Extract summary from dict ─────────────────────────────────────────────
    result_dict = report.as_dict()
    metrics = result_dict["metrics"]

    # metrics[0] = DatasetDriftMetric  (overall)
    # metrics[1] = DataDriftTable      (per-column)
    dataset_result = metrics[0]["result"]
    table_result = metrics[1]["result"]

    per_column = []
    for col, info in table_result.get("drift_by_columns", {}).items():
        per_column.append({
            "column":           col,
            "stattest":         info.get("stattest_name", ""),
            "drift_score":      round(float(info.get("drift_score", 0.0)), 6),
            "drift_detected":   bool(info.get("drift_detected", False)),
            "threshold":        float(info.get("stattest_threshold", 0.05)),
        })

    summary = {
        "report_name":      report_name,
        "drift_detected":   bool(dataset_result["dataset_drift"]),
        "drifted_columns":  int(dataset_result["number_of_drifted_columns"]),
        "total_columns":    int(dataset_result["number_of_columns"]),
        "share_drifted":    round(float(dataset_result["share_of_drifted_columns"]), 4),
        "per_column":       per_column,
    }

    # ── Persist JSON summary ──────────────────────────────────────────────────
    json_path = REPORTS_DIR / f"{report_name}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not BUZZ_SCORES_PATH.exists():
        print(f"ERROR: {BUZZ_SCORES_PATH} not found. Run `dvc repro` first.")
        sys.exit(1)

    reference_df = load_reference()
    print(f"Reference snapshot: {len(reference_df)} tickers "
          f"from {BUZZ_SCORES_PATH.relative_to(_ROOT)}")
    print(f"Tickers: {list(reference_df['ticker'])}")
    print(f"Columns monitored: {DRIFT_COLUMNS}\n")

    scenarios = [
        ("no_drift",        "no_drift_report"),
        ("sentiment_drift", "sentiment_drift_report"),
        ("volume_drift",    "volume_drift_report"),
    ]

    summaries = []
    for drift_type, report_name in scenarios:
        current_df = simulate_current_snapshot(reference_df, drift_type)
        summary = generate_drift_report(reference_df, current_df, report_name)
        summaries.append(summary)

        drift_flag = "YES" if summary["drift_detected"] else "NO"
        print(f"[{drift_type:<16}]  drift={drift_flag}  "
              f"drifted_cols={summary['drifted_columns']}/{summary['total_columns']}  "
              f"share={summary['share_drifted']:.2f}")
        for col_info in summary["per_column"]:
            flag = "DRIFT" if col_info["drift_detected"] else "  ok "
            print(f"    {flag}  {col_info['column']:<16}  "
                  f"score={col_info['drift_score']:.4f}  "
                  f"({col_info['stattest']}  threshold={col_info['threshold']})")
        print()

    # ── Summary table ─────────────────────────────────────────────────────────
    header = f"{'Scenario':<20} {'Drift?':>7} {'Drifted/Total':>14} {'Share':>7}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for s in summaries:
        name = s["report_name"].replace("_report", "")
        drift = "YES" if s["drift_detected"] else "NO"
        ratio = f"{s['drifted_columns']}/{s['total_columns']}"
        print(f"{name:<20} {drift:>7} {ratio:>14} {s['share_drifted']:>7.2f}")
    print(sep)

    print(f"\nReports saved to: {REPORTS_DIR}")
    for _, report_name in scenarios:
        html = REPORTS_DIR / f"{report_name}.html"
        jsn = REPORTS_DIR / f"{report_name}.json"
        print(f"  {html.name}  ({html.stat().st_size // 1024} KB)")
        print(f"  {jsn.name}")


if __name__ == "__main__":
    main()
