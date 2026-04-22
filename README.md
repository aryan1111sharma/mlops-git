# SenTrade — MLOps Pipeline for Sentiment-Driven Stock Signals

[![CI](https://github.com/aryansally/sentrade-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/aryansally/sentrade-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![MLflow](https://img.shields.io/badge/mlflow-2.17.0-orange)
![DVC](https://img.shields.io/badge/dvc-3.55.0-purple)
![Evidently](https://img.shields.io/badge/evidently-0.4.33-green)

## Overview

SenTrade is a production-grade MLOps pipeline that ingests financial news from 8 RSS feeds, runs FinBERT (ProsusAI/finbert) sentiment inference on ticker mentions, and emits BUY/SELL/WATCH/HOLD signals for a watchlist of 25 Indian and US stocks. The system is structured around the full MLOps lifecycle: versioned data (DVC), tracked experiments (MLflow), containerised services (Docker + GCP Cloud Run), automated CI/CD (GitHub Actions), and real-time drift detection (Evidently). It was built as an academic mini-project demonstrating end-to-end MLOps practice on a pre-trained NLP model.

---

## Architecture

![SenTrade Architecture](docs/architecture.png)

**Data flow (left to right):**
8 RSS feeds are scraped every 30 minutes → ticker mentions are extracted with a regex watchlist matcher → FinBERT scores each mention → a signal classifier emits BUY/SELL/WATCH/HOLD based on the sentiment delta vs. a configurable 2-hour prior. Every stage writes a versioned Parquet snapshot tracked by DVC. Signals and buzz scores are persisted to SQLite and surfaced through a FastAPI real-time endpoint, a Streamlit dashboard, and optional Telegram alerts. MLflow tracks inference-config experiment variants; Evidently monitors feature-distribution drift across pipeline runs.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Ingestion** | feedparser · requests | Scrape 8 RSS feeds, parse articles |
| **ML Model** | FinBERT (ProsusAI/finbert) · Transformers 4.46 | Financial sentiment classification |
| **Pipeline** | DVC 3.55 · APScheduler | 4-stage DAG + 30-min scheduled runs |
| **Storage** | SQLite · Parquet (pyarrow) | Runtime DB · DVC-versioned snapshots |
| **Serving** | FastAPI 0.115 · Uvicorn | Real-time `/score` + `/signals/latest` |
| **Dashboard** | Streamlit 1.39 · Plotly | Signal visualisation and buzz history |
| **Alerts** | Telegram Bot API | BUY/SELL signal push notifications |
| **Experiment Tracking** | MLflow 2.17 | 6-variant inference-config sweep |
| **Monitoring** | Evidently 0.4.33 | Wasserstein drift detection on 3 features |
| **CI/CD** | GitHub Actions | Lint → test → Docker build (push on merge) |
| **Containerisation** | Docker (multi-stage builds) | API, pipeline, dashboard images |
| **Cloud** | GCP Cloud Run · Artifact Registry | Serverless deployment, asia-south1 |

---

## MLOps Lifecycle Coverage

| Rubric Criterion | Implementation |
|-----------------|----------------|
| **Data versioning** | DVC 3-stage pipeline; raw + processed Parquet tracked in `dvc.yaml`; `dvc push` to GCS remote |
| **Experiment tracking** | MLflow `sentrade-signal-tuning` experiment; 6 runs with params + metrics + signal JSON artifact |
| **Reproducible pipeline** | `dvc repro` re-runs all 4 stages deterministically from `dvc.lock` |
| **Model serving** | FastAPI `/score` (real-time FinBERT inference) + `/signals/latest` (latest DB signals) |
| **Containerisation** | Three multi-stage Dockerfiles (CPU-only torch); FinBERT baked into image at build time |
| **CI/CD** | `ci.yml`: ruff lint → pytest (26 tests) → docker build; `cd.yml`: push to Artifact Registry + Cloud Run deploy |
| **Drift monitoring** | Evidently Wasserstein drift on `mention_count`, `avg_sentiment`, `buzz_score`; HTML + JSON reports saved |
| **Modular codebase** | `src/` (pure logic) · `db/` (all SQL) · `pipelines/` (DVC stages) · `api/` · `dashboard/` · `monitoring/` |
| **Configuration management** | `config/config.yaml` (app) + `config/inference_config.yaml` (MLflow params); no hardcoded values |
| **Structured logging** | `monitoring/logger.py`; all pipeline stages use `logging` with ISO timestamps |

---

## Project Structure

```
sentrade-mlops/
├── api/
│   └── main.py               # FastAPI: /health, /score, /signals/latest
├── alerts/
│   └── telegram.py           # Telegram BUY/SELL alerts
├── config/
│   ├── config.yaml           # Watchlist, feeds, scheduler settings
│   └── inference_config.yaml # MLflow-tracked signal thresholds
├── dashboard/
│   └── app.py                # Streamlit buzz + signal dashboard
├── db/
│   ├── repository.py         # All SQL (no raw queries elsewhere)
│   └── schema.py             # DDL: buzz_scores, signals, mentions
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.pipeline
│   └── Dockerfile.dashboard
├── docs/
│   ├── architecture.svg
│   └── architecture.png
├── monitoring/
│   ├── drift.py              # Evidently drift detection (3 scenarios)
│   ├── logger.py             # Structured logging helpers
│   ├── metrics.py            # Prometheus-style metric stubs
│   └── reports/              # Generated HTML + JSON drift reports
├── pipelines/
│   ├── ingest.py             # DVC stage 1: scrape → articles.parquet
│   ├── extract.py            # DVC stage 2: mentions.parquet
│   ├── score.py              # DVC stage 3: buzz_scores.parquet
│   ├── signal_stage.py       # DVC stage 4: signals.parquet + SQLite
│   └── run_pipeline.py       # Orchestrator + APScheduler entry point
├── scripts/
│   └── generate_architecture_diagram.py
├── src/
│   ├── scraper.py            # RSS feed scraping
│   ├── extractor.py          # Ticker mention extraction
│   ├── sentiment.py          # FinBERT singleton + scoring
│   ├── buzz.py               # Weighted buzz score computation
│   ├── price.py              # yfinance price fetching
│   └── signals.py            # Signal classification (pure functions)
├── tests/
│   ├── test_extractor.py     # 10 unit tests
│   ├── test_signals.py       # 14 unit tests
│   └── test_pipeline.py      # 2 integration tests
├── .github/workflows/
│   ├── ci.yml                # Lint + test + Docker build
│   └── cd.yml                # Build + push + Cloud Run deploy
├── conftest.py
├── docker-compose.yml        # 4 services: api, pipeline, dashboard, mlflow
├── dvc.yaml                  # 4-stage DVC pipeline definition
├── mlflow_experiments.py     # 6-variant inference-config sweep
├── requirements.txt
└── requirements-dev.txt
```

---

## Setup

### Prerequisites

- Python 3.11
- Docker Desktop
- Google Cloud SDK (`gcloud`) configured
- Git

### Local installation

```bash
git clone <repo-url>
cd sentrade-mlops

conda create -n sentrade_mlops python=3.11 -y
conda activate sentrade_mlops

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env   # fill in TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
```

### Running the pipeline

```bash
# One-shot run
python pipelines/run_pipeline.py

# Scheduled (every 30 min + 9 AM IST digest)
python pipelines/run_pipeline.py --schedule
```

### Running the API

```bash
uvicorn api.main:app --reload --port 8000
```

Open http://localhost:8000/docs for interactive Swagger UI.

### Running the dashboard

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501.

---

## MLflow Experiments

`mlflow_experiments.py` sweeps 6 variants of the signal thresholds against the pre-scored `buzz_scores.parquet` — no re-inference required.

| Run name | `buy_delta` | `buy_floor` | `amplifier` |
|----------|-------------|-------------|-------------|
| baseline | 0.20 | 0.60 | 0.10 |
| aggressive_buy | 0.15 | 0.60 | 0.10 |
| conservative_buy | 0.25 | 0.60 | 0.10 |
| lenient_sentiment | 0.20 | 0.50 | 0.10 |
| strict_sentiment | 0.20 | 0.70 | 0.10 |
| high_buzz | 0.20 | 0.60 | 0.15 |

```bash
# Run the sweep
python mlflow_experiments.py

# Start the MLflow UI
mlflow ui --host 127.0.0.1 --port 5000
```

Then open http://127.0.0.1:5000 and navigate to the `sentrade-signal-tuning` experiment.

---

## Data Versioning (DVC)

```bash
# Reproduce the full 4-stage pipeline
dvc repro

# Push artifacts to remote storage
dvc push

# Pull artifacts from remote (e.g., after a fresh clone)
dvc pull
```

The four stages and their Parquet outputs:

| Stage | Input | Output |
|-------|-------|--------|
| `ingest` | RSS feeds + config | `data/raw/articles.parquet` |
| `extract` | articles.parquet | `data/processed/mentions.parquet` |
| `score` | mentions.parquet | `data/processed/buzz_scores.parquet` |
| `signal` | buzz_scores.parquet | `data/processed/signals.parquet` |

---

## Drift Monitoring

```bash
python monitoring/drift.py
```

Runs three synthetic drift scenarios against the reference `buzz_scores.parquet` using Evidently (Wasserstein distance, threshold 0.15):

| Scenario | Drift detected | Drifted columns |
|----------|---------------|-----------------|
| `no_drift` | No | 0/3 |
| `sentiment_drift` (−0.3 shift) | **Yes** | 2/3 (`avg_sentiment`, `buzz_score`) |
| `volume_drift` (0.5–2× mentions) | **Yes** | 2/3 (`mention_count`, `buzz_score`) |

HTML reports are saved to `monitoring/reports/`. Open any `.html` file in a browser for the full interactive Evidently dashboard.

---

## Deployment

### Local (Docker Compose)

```bash
docker-compose up
```

Services:
- `sentrade-api` → http://localhost:8000
- `sentrade-dashboard` → http://localhost:8501
- `sentrade-pipeline` → runs `run_pipeline.py --schedule`
- `sentrade-mlflow` → http://localhost:5000

### Cloud (AWS App Runner)

Images are pushed to AWS ECR and the API is deployed to App Runner via `cd.yml` on every merge to `main`.

- **ECR repository** — `788365607334.dkr.ecr.ap-south-1.amazonaws.com/sentrade-api`
- **Live URL** — https://pxkm9enapv.ap-south-1.awsapprunner.com
- **Endpoints** — `/health`, `/score`, `/signals/latest`, `/docs`

Required GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`.

---

## CI/CD

Every push to `main` or `master` triggers `.github/workflows/ci.yml`:

1. **Lint** — `ruff check .` (E, F, W, I rules)
2. **Test** — `pytest tests/ -v` (26 tests, Python 3.11)
3. **Docker build** — all 3 images built (no push); uses GHA layer cache

On merge to `main`, `cd.yml` additionally:
4. Builds and pushes images to AWS ECR
5. Deploys API to AWS App Runner

---

## Testing

```bash
pytest tests/ -v
```

26 tests across three files:

| File | Tests | Covers |
|------|-------|--------|
| `test_extractor.py` | 10 | Ticker extraction, false-positive filtering, case handling |
| `test_signals.py` | 14 | Signal classification, confidence scoring, edge cases |
| `test_pipeline.py` | 2 | End-to-end pipeline smoke + BUY signal integration test |

---

## Limitations & Future Work

- **Single-snapshot drift baseline** — Evidently reference is one live scrape; a rolling 7-day window would give more reliable drift baselines in production.
- **No FinBERT fine-tuning** — ProsusAI/finbert is used off-the-shelf; a labelled Indian market dataset could meaningfully improve NSE ticker recall.
- **Stateless API with ephemeral DB** — Cloud Run containers are stateless; the SQLite DB is recreated on each cold start. A managed database (Cloud SQL or Firestore) is needed for production persistence.
- **Small watchlist + limited feeds** — 25 tickers across 8 feeds produces sparse mention data; many tickers have zero mentions per run, limiting signal diversity.
- **yfinance reliability** — NSE price fetches fail intermittently; price context in buzz scores is often `None`, weakening the signal layer.

---

## License

Academic project — M.Tech AI/ML, SIT Pune.
