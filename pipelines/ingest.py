"""DVC stage 1 — Ingest: scrape RSS feeds and write raw articles as Parquet.

Input:  config/config.yaml
Output: data/raw/articles.parquet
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


def run(config: dict, output_dir: Path = Path("data/raw")) -> Path:
    from src.scraper import scrape_all

    articles = scrape_all(
        feeds=config["scraping"]["feeds"],
        max_articles_per_feed=config["scraping"]["max_articles_per_feed"],
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "articles.parquet"

    df = pd.DataFrame(articles)
    df.to_parquet(out_path, index=False)
    print(f"[ingest] {len(articles)} articles → {out_path}")
    return out_path


if __name__ == "__main__":
    cfg_path = _ROOT / "config" / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    run(cfg)
