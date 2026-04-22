"""MLflow inference config experiment sweeper.

Runs 6 variants of signal thresholds against the pre-scored buzz_scores.parquet
produced by the DVC pipeline. No news re-fetching and no FinBERT re-inference —
only the signal classification layer is re-evaluated under each config.

Prior sentiment is held at 0.0 (neutral baseline) for all tickers so that
signal counts are driven purely by threshold differences across variants.

Usage:
    python mlflow_experiments.py
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import mlflow
import pandas as pd
import yaml

from src.signals import classify_signal, compute_confidence

EXPERIMENT_NAME = "sentrade-signal-tuning"
BUZZ_SCORES_PATH = _ROOT / "data" / "processed" / "buzz_scores.parquet"
INFERENCE_CONFIG_PATH = _ROOT / "config" / "inference_config.yaml"

# Neutral prior sentiment for all tickers — held constant across all variants
# so that metric differences reflect threshold changes only, not data changes.
PRIOR_SENTIMENT = 0.0

CONFIDENCE_SCORE = {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.25}


def load_base_config() -> dict:
    with open(INFERENCE_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def build_variants(base: dict) -> list[tuple[str, dict]]:
    """Return 6 (name, cfg) pairs — single-param tweaks around baseline."""
    def variant(name, delta=None, floor=None, amplifier=None):
        c = copy.deepcopy(base)
        if delta is not None:
            c["signal_thresholds"]["buy_delta_threshold"] = delta
        if floor is not None:
            c["signal_thresholds"]["buy_sentiment_floor"] = floor
        if amplifier is not None:
            c["buzz_formula"]["mention_amplifier"] = amplifier
        return name, c

    return [
        variant("baseline"),
        variant("aggressive_buy",    delta=0.15),
        variant("conservative_buy",  delta=0.25),
        variant("lenient_sentiment", floor=0.50),
        variant("strict_sentiment",  floor=0.70),
        variant("high_buzz",         amplifier=0.15),
    ]


def run_variant(name: str, cfg: dict, buzz_df: pd.DataFrame) -> dict:
    """Execute one experiment run and return the metrics dict."""
    thresholds = cfg["signal_thresholds"]
    amplifier = cfg["buzz_formula"]["mention_amplifier"]

    params = {
        "buy_delta_threshold":   thresholds["buy_delta_threshold"],
        "buy_sentiment_floor":   thresholds["buy_sentiment_floor"],
        "mention_amplifier":     amplifier,
        # fixed params — logged for full reproducibility
        "sell_delta_threshold":  thresholds["sell_delta_threshold"],
        "sell_sentiment_ceiling": thresholds["sell_sentiment_ceiling"],
        "watch_delta_threshold": thresholds["watch_delta_threshold"],
    }

    signals = []
    for _, row in buzz_df.iterrows():
        ticker = row["ticker"]
        sentiment_now = float(row["avg_sentiment"])
        signal, delta = classify_signal(sentiment_now, PRIOR_SENTIMENT, thresholds)
        confidence_label = compute_confidence(int(row["mention_count"]))
        signals.append({
            "ticker":          ticker,
            "signal":          signal,
            "confidence":      confidence_label,
            "sentiment_now":   round(sentiment_now, 4),
            "sentiment_before": PRIOR_SENTIMENT,
            "delta":           round(delta, 4) if delta is not None else None,
            "articles_count":  int(row["mention_count"]),
        })

    counts = {"BUY": 0, "SELL": 0, "WATCH": 0, "HOLD": 0}
    conf_scores = []
    for s in signals:
        counts[s["signal"]] += 1
        conf_scores.append(CONFIDENCE_SCORE[s["confidence"]])

    avg_conf = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0

    metrics = {
        "buy_count":       counts["BUY"],
        "sell_count":      counts["SELL"],
        "watch_count":     counts["WATCH"],
        "hold_count":      counts["HOLD"],
        "actionable_count": counts["BUY"] + counts["SELL"],
        "avg_confidence":  avg_conf,
    }

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # Artifact: signals JSON
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix=f"signals_{name}_",
            delete=False, dir=tempfile.gettempdir()
        ) as f:
            json.dump({"run": name, "prior_sentiment": PRIOR_SENTIMENT, "signals": signals}, f, indent=2)
            artifact_path = f.name
        mlflow.log_artifact(artifact_path, artifact_path="signals")

    return {"name": name, "params": params, "metrics": metrics, "signals": signals}


def print_summary(results: list[dict]) -> None:
    header = f"{'Run':<22} {'delta':>6} {'floor':>6} {'amp':>5} | {'BUY':>4} {'SELL':>5} {'WATCH':>6} {'HOLD':>5} {'ACT':>4} {'avgConf':>8}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        p = r["params"]
        m = r["metrics"]
        print(
            f"{r['name']:<22} {p['buy_delta_threshold']:>6.2f} {p['buy_sentiment_floor']:>6.2f} {p['mention_amplifier']:>5.2f}"
            f" | {m['buy_count']:>4} {m['sell_count']:>5} {m['watch_count']:>6} {m['hold_count']:>5}"
            f" {m['actionable_count']:>4} {m['avg_confidence']:>8.4f}"
        )
    print(sep + "\n")


if __name__ == "__main__":
    if not BUZZ_SCORES_PATH.exists():
        print(f"ERROR: {BUZZ_SCORES_PATH} not found. Run `dvc repro` first.")
        sys.exit(1)

    buzz_df = pd.read_parquet(BUZZ_SCORES_PATH)
    print(f"Loaded {len(buzz_df)} scored tickers from {BUZZ_SCORES_PATH}")
    print(f"Tickers: {list(buzz_df['ticker'])}\n")

    base_cfg = load_base_config()
    variants = build_variants(base_cfg)

    print(f"MLflow experiment: '{EXPERIMENT_NAME}'")
    print(f"Prior sentiment (fixed): {PRIOR_SENTIMENT}  (neutral baseline)\n")

    results = []
    for name, cfg in variants:
        result = run_variant(name, cfg, buzz_df)
        m = result["metrics"]
        print(
            f"  [{name}]  BUY={m['buy_count']} SELL={m['sell_count']} "
            f"WATCH={m['watch_count']} HOLD={m['hold_count']} "
            f"actionable={m['actionable_count']} avg_conf={m['avg_confidence']}"
        )
        results.append(result)

    print_summary(results)

    tracking_uri = mlflow.get_tracking_uri()
    print(f"MLflow tracking URI : {tracking_uri}")
    print(f"mlruns/ folder      : {_ROOT / 'mlruns'}")
    print("\nAll 6 runs logged successfully.")
