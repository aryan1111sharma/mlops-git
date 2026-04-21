"""DVC stage 2 — Extract: read raw articles Parquet, extract ticker mentions.

Input:  data/raw/articles.parquet, config/config.yaml
Output: data/processed/mentions.parquet
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_PIPELINES_DIR = str(Path(__file__).parent)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
sys.path = [p for p in sys.path if p != _PIPELINES_DIR]

import json
from datetime import datetime

import pandas as pd
import yaml


def _serialize_matched_texts(matched_texts):
    """Convert list-of-dicts with datetime timestamps to JSON string."""
    serializable = []
    for m in matched_texts:
        entry = dict(m)
        if isinstance(entry.get("timestamp"), datetime):
            entry["timestamp"] = entry["timestamp"].isoformat()
        serializable.append(entry)
    return json.dumps(serializable)


def run(
    raw_path: Path,
    watchlist: dict,
    output_dir: Path = Path("data/processed"),
) -> Path:
    from src.extractor import extract_tickers

    df = pd.read_parquet(raw_path)
    articles = df.to_dict(orient="records")

    extracted = extract_tickers(articles, watchlist)

    rows = []
    for ticker, data in extracted.items():
        rows.append({
            "ticker": ticker,
            "mention_count": data["mention_count"],
            "matched_texts": _serialize_matched_texts(data["matched_texts"]),
        })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "mentions.parquet"

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    print(f"[extract] {len(rows)} tickers mentioned → {out_path}")
    return out_path


if __name__ == "__main__":
    cfg_path = _ROOT / "config" / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    run(
        raw_path=_ROOT / "data" / "raw" / "articles.parquet",
        watchlist=cfg["watchlist"],
    )
