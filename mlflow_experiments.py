"""MLflow inference config experiment sweeper.

Runs 6 variants of signal thresholds against the pre-scored buzz_scores.parquet
produced by the DVC pipeline. No news re-fetching and no FinBERT re-inference —
only the signal classification layer is re-evaluated under each config.

Each run logs:
  Params   — 6 threshold/formula values
  Metrics  — buy/sell/watch/hold counts, actionable_count, avg_confidence
  Tags     — description, dataset path, Python version, model name
  Artifacts:
    signals/signals_{name}.json   — per-ticker signal records
    config/inference_config.yaml  — exact config snapshot used
    environment/requirements.txt  — pip dependencies at run time
    environment/python_env.yaml   — Python version + pip package list

Usage:
    python mlflow_experiments.py
"""
import copy
import json
import subprocess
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
REQUIREMENTS_PATH = _ROOT / "requirements.txt"

# Neutral prior sentiment — held constant so metric differences reflect
# threshold changes only, not data variation between runs.
PRIOR_SENTIMENT = 0.0

CONFIDENCE_SCORE = {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.25}


# ── helpers ───────────────────────────────────────────────────────────────────

def load_base_config() -> dict:
    with open(INFERENCE_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _pip_freeze() -> str:
    """Return pip freeze output as a string."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True, text=True, timeout=30,
        )
        return result.stdout
    except Exception:
        return "# pip freeze unavailable\n"


def _python_env_yaml() -> str:
    """Generate a python_env.yaml string matching MLflow's pyfunc convention."""
    import platform
    return yaml.dump({
        "python": platform.python_version(),
        "build_dependencies": ["pip"],
        "dependencies": ["-r requirements.txt"],
    }, default_flow_style=False)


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


# ── core run ──────────────────────────────────────────────────────────────────

def run_variant(
    name: str,
    cfg: dict,
    buzz_df: pd.DataFrame,
    pip_freeze_text: str,
    python_env_text: str,
) -> dict:
    """Execute one experiment run, log everything, return result dict."""
    thresholds = cfg["signal_thresholds"]
    amplifier = cfg["buzz_formula"]["mention_amplifier"]

    params = {
        "buy_delta_threshold":    thresholds["buy_delta_threshold"],
        "buy_sentiment_floor":    thresholds["buy_sentiment_floor"],
        "mention_amplifier":      amplifier,
        "sell_delta_threshold":   thresholds["sell_delta_threshold"],
        "sell_sentiment_ceiling": thresholds["sell_sentiment_ceiling"],
        "watch_delta_threshold":  thresholds["watch_delta_threshold"],
    }

    signals = []
    for _, row in buzz_df.iterrows():
        ticker = row["ticker"]
        sentiment_now = float(row["avg_sentiment"])
        signal, delta = classify_signal(sentiment_now, PRIOR_SENTIMENT, thresholds)
        confidence_label = compute_confidence(int(row["mention_count"]))
        signals.append({
            "ticker":           ticker,
            "signal":           signal,
            "confidence":       confidence_label,
            "sentiment_now":    round(sentiment_now, 4),
            "sentiment_before": PRIOR_SENTIMENT,
            "delta":            round(delta, 4) if delta is not None else None,
            "articles_count":   int(row["mention_count"]),
        })

    counts = {"BUY": 0, "SELL": 0, "WATCH": 0, "HOLD": 0}
    conf_scores = []
    for s in signals:
        counts[s["signal"]] += 1
        conf_scores.append(CONFIDENCE_SCORE[s["confidence"]])

    avg_conf = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0

    metrics = {
        "buy_count":        counts["BUY"],
        "sell_count":       counts["SELL"],
        "watch_count":      counts["WATCH"],
        "hold_count":       counts["HOLD"],
        "actionable_count": counts["BUY"] + counts["SELL"],
        "avg_confidence":   avg_conf,
    }

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=name):

        # ── params + metrics ──────────────────────────────────────────────────
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # ── tags ─────────────────────────────────────────────────────────────
        import platform
        mlflow.set_tags({
            "mlflow.note.content": (
                f"Signal threshold sweep variant '{name}'. "
                f"Prior sentiment fixed at {PRIOR_SENTIMENT} (neutral). "
                f"Reference data: {BUZZ_SCORES_PATH.name} ({len(buzz_df)} tickers)."
            ),
            "variant":        name,
            "model":          "ProsusAI/finbert",
            "python_version": platform.python_version(),
            "dataset":        str(BUZZ_SCORES_PATH.relative_to(_ROOT)),
            "prior_sentiment": str(PRIOR_SENTIMENT),
        })

        # ── artifact 1: signals JSON ──────────────────────────────────────────
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix=f"signals_{name}_",
            delete=False, dir=tempfile.gettempdir()
        ) as f:
            json.dump(
                {"run": name, "prior_sentiment": PRIOR_SENTIMENT, "signals": signals},
                f, indent=2,
            )
            signals_tmp = f.name
        mlflow.log_artifact(signals_tmp, artifact_path="signals")

        # ── artifact 2: inference_config.yaml snapshot ───────────────────────
        mlflow.log_artifact(str(INFERENCE_CONFIG_PATH), artifact_path="config")

        # ── artifact 3: requirements.txt ─────────────────────────────────────
        mlflow.log_artifact(str(REQUIREMENTS_PATH), artifact_path="environment")

        # ── artifact 4: pip freeze (full installed env) ───────────────────────
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", prefix="pip_freeze_",
            delete=False, dir=tempfile.gettempdir()
        ) as f:
            f.write(pip_freeze_text)
            freeze_tmp = f.name
        mlflow.log_artifact(freeze_tmp, artifact_path="environment")

        # ── artifact 5: python_env.yaml ───────────────────────────────────────
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", prefix="python_env_",
            delete=False, dir=tempfile.gettempdir()
        ) as f:
            f.write(python_env_text)
            env_tmp = f.name
        mlflow.log_artifact(env_tmp, artifact_path="environment")

    return {"name": name, "params": params, "metrics": metrics, "signals": signals}


# ── summary printer ───────────────────────────────────────────────────────────

def print_summary(results: list[dict]) -> None:
    header = (
        f"{'Run':<22} {'delta':>6} {'floor':>6} {'amp':>5} | "
        f"{'BUY':>4} {'SELL':>5} {'WATCH':>6} {'HOLD':>5} {'ACT':>4} {'avgConf':>8}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in results:
        p = r["params"]
        m = r["metrics"]
        print(
            f"{r['name']:<22} {p['buy_delta_threshold']:>6.2f} "
            f"{p['buy_sentiment_floor']:>6.2f} {p['mention_amplifier']:>5.2f}"
            f" | {m['buy_count']:>4} {m['sell_count']:>5} {m['watch_count']:>6} "
            f"{m['hold_count']:>5} {m['actionable_count']:>4} {m['avg_confidence']:>8.4f}"
        )
    print(sep + "\n")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not BUZZ_SCORES_PATH.exists():
        print(f"ERROR: {BUZZ_SCORES_PATH} not found. Run `dvc repro` first.")
        sys.exit(1)

    buzz_df = pd.read_parquet(BUZZ_SCORES_PATH)
    print(f"Loaded {len(buzz_df)} scored tickers from {BUZZ_SCORES_PATH}")
    print(f"Tickers: {list(buzz_df['ticker'])}\n")

    base_cfg = load_base_config()
    variants = build_variants(base_cfg)

    print(f"MLflow experiment : '{EXPERIMENT_NAME}'")
    print(f"Prior sentiment   : {PRIOR_SENTIMENT}  (neutral baseline)")
    print("Collecting environment info...")
    pip_freeze_text = _pip_freeze()
    python_env_text = _python_env_yaml()
    print(f"  pip freeze      : {len(pip_freeze_text.splitlines())} packages\n")

    results = []
    for name, cfg in variants:
        result = run_variant(name, cfg, buzz_df, pip_freeze_text, python_env_text)
        m = result["metrics"]
        print(
            f"  [{name}]  BUY={m['buy_count']} SELL={m['sell_count']} "
            f"WATCH={m['watch_count']} HOLD={m['hold_count']} "
            f"actionable={m['actionable_count']} avg_conf={m['avg_confidence']}"
        )
        results.append(result)

    print_summary(results)

    print(f"MLflow tracking URI : {mlflow.get_tracking_uri()}")
    print(f"mlruns/ folder      : {_ROOT / 'mlruns'}")
    print("\nAll 6 runs logged successfully.")
    print("Open http://127.0.0.1:5000 and navigate to 'sentrade-signal-tuning'.")
    print("Each run now shows: Params, Metrics, Tags, and Artifacts (signals/, config/, environment/).")
