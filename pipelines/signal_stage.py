"""DVC stage 4 — Signal: classify BUY/SELL/WATCH/HOLD signals from buzz scores.

NOTE: Named signal_stage.py (not signal.py) to avoid shadowing the Python stdlib
'signal' module when pipelines/ is on sys.path — torch.multiprocessing imports it.

Input:  data/processed/buzz_scores.parquet, config/inference_config.yaml
Output: data/processed/signals.parquet  (also persists to SQLite via db.repository)
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_PIPELINES_DIR = str(Path(__file__).parent)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path = [p for p in sys.path if p != _PIPELINES_DIR]

import pandas as pd
import yaml


def run(
    buzz_scores_path: Path,
    inference_cfg: dict,
    output_dir: Path = Path("data/processed"),
) -> list:
    from db.repository import get_prior_sentiment, save_signals
    from db.schema import init_db
    from src.signals import generate_signals

    init_db()

    df = pd.read_parquet(buzz_scores_path)
    buzz = df.to_dict(orient="records")

    history = {b["ticker"]: get_prior_sentiment(b["ticker"], hours=2) for b in buzz}
    signals = generate_signals(buzz, history, cfg=inference_cfg)
    save_signals(signals)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "signals.parquet"

    pd.DataFrame(signals).to_parquet(out_path, index=False)
    print(f"[signal] {len(signals)} signals → {out_path}")
    return signals


if __name__ == "__main__":
    inf_cfg_path = _ROOT / "config" / "inference_config.yaml"
    with open(inf_cfg_path) as f:
        inf_cfg = yaml.safe_load(f)
    run(
        buzz_scores_path=_ROOT / "data" / "processed" / "buzz_scores.parquet",
        inference_cfg=inf_cfg,
    )
