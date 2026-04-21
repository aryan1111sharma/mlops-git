"""DVC stage 3 — Score: run FinBERT on mentions, compute buzz scores.

Input:  data/processed/mentions.parquet, config/inference_config.yaml
Output: data/processed/buzz_scores.parquet
"""
import json
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_PIPELINES_DIR = str(Path(__file__).parent)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path = [p for p in sys.path if p != _PIPELINES_DIR]

import pandas as pd
import yaml


def _deserialize_matched_texts(json_str):
    """Restore list-of-dicts, converting ISO timestamp strings back to datetimes."""
    entries = json.loads(json_str)
    for entry in entries:
        if isinstance(entry.get("timestamp"), str):
            entry["timestamp"] = datetime.fromisoformat(entry["timestamp"])
    return entries


def run(
    mentions_path: Path,
    config: dict,
    inference_cfg: dict,
    output_dir: Path = Path("data/processed"),
) -> Path:
    from src.buzz import compute_buzz_scores
    from src.sentiment import load_model

    load_model()

    df = pd.read_parquet(mentions_path)

    # Reconstruct the extracted dict from the flat Parquet rows so compute_buzz_scores
    # gets the same shape that ingest/extract produced in the live pipeline.
    extracted = {}
    for _, row in df.iterrows():
        extracted[row["ticker"]] = {
            "mention_count": int(row["mention_count"]),
            "matched_texts": _deserialize_matched_texts(row["matched_texts"]),
        }

    buzz = compute_buzz_scores(
        extracted,
        indian_tickers=config["watchlist"].get("indian", []),
        cfg=inference_cfg,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "buzz_scores.parquet"

    # mention_details contains nested dicts — serialize to JSON for Parquet storage
    buzz_flat = []
    for b in buzz:
        row = dict(b)
        row["mention_details"] = json.dumps(
            [
                {**m, "timestamp": m["timestamp"].isoformat() if isinstance(m.get("timestamp"), datetime) else m.get("timestamp")}
                for m in b.get("mention_details", [])
            ]
        )
        buzz_flat.append(row)

    pd.DataFrame(buzz_flat).to_parquet(out_path, index=False)
    print(f"[score] {len(buzz)} buzz scores → {out_path}")
    return out_path


if __name__ == "__main__":
    cfg_path = _ROOT / "config" / "config.yaml"
    inf_cfg_path = _ROOT / "config" / "inference_config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    with open(inf_cfg_path) as f:
        inf_cfg = yaml.safe_load(f)
    run(
        mentions_path=_ROOT / "data" / "processed" / "mentions.parquet",
        config=cfg,
        inference_cfg=inf_cfg,
    )
