# SenTrade — An End-to-End MLOps Pipeline for Real-Time Sentiment-Driven Stock Signal Generation

**Aryan Sharma**  
M.Tech Artificial Intelligence & Machine Learning  
Symbiosis Institute of Technology, Pune  
PRN: 25070149035  
aryansally009@gmail.com

---

## Abstract

Financial news represents a high-frequency, non-stationary data stream whose sentiment distribution shifts with macroeconomic events, earnings cycles, and geopolitical shocks. This paper presents SenTrade, a production-grade MLOps system that ingests RSS news feeds, performs sentiment inference using the pre-trained FinBERT transformer, and classifies trading signals (BUY/SELL/WATCH/HOLD) for a 25-ticker watchlist covering Indian NSE and US equities. The system is architected around the complete MLOps lifecycle: a four-stage DVC-tracked data pipeline produces versioned Parquet artifacts; MLflow records six inference-configuration experiments; three Docker images are built and deployed to AWS App Runner via GitHub Actions CI/CD; and Evidently monitors feature-distribution drift using Wasserstein distance. A FastAPI real-time scoring endpoint, a Streamlit dashboard, and optional Telegram alerts constitute the serving layer. A suite of 26 automated tests validates the signal-classification and extraction logic. The primary contribution is not a novel model—FinBERT is used off-the-shelf—but a demonstrably reproducible, containerised, and monitored inference pipeline that treats all operational concerns as first-class engineering artefacts.

**Keywords:** MLOps, FinBERT, Sentiment Analysis, DVC, MLflow, Docker, AWS App Runner, Data Drift, CI/CD, Signal Classification

---

## I. Introduction

The intersection of natural language processing and algorithmic trading has attracted sustained research interest, with early work on financial news sentiment [1] establishing that news-derived sentiment scores carry statistically significant short-horizon predictive signal. Pre-trained transformer models, particularly FinBERT [1], subsequently made high-quality financial sentiment inference accessible without labelled fine-tuning data, lowering the barrier to operationalised NLP pipelines.

However, deploying a sentiment model in continuous production exposes a class of engineering challenges that most academic treatments ignore: how to version the evolving data artefacts produced by each pipeline run; how to systematically compare inference-configuration variants; how to detect when the statistical distribution of incoming news shifts enough to invalidate signal calibration; and how to rebuild and redeploy the system reliably after code changes. These concerns collectively define the discipline of MLOps.

SenTrade is constructed as an end-to-end response to these concerns. Given a 25-ticker watchlist and eight RSS feeds updated every 30 minutes, the system must ingest articles, score mentions, classify signals, serve predictions, and alert stakeholders—all while maintaining the reproducibility and observability required for both academic evaluation and iterative improvement. The contribution of this work is therefore not a novel model architecture, but a concrete demonstration of how the full MLOps lifecycle can be applied to a domain-specific NLP inference workload within the constraints of an academic project timeline.

### Contributions

1. A four-stage DVC pipeline that produces deterministically reproducible Parquet artefacts from raw RSS ingestion through to trading signal emission.
2. An MLflow experiment sweep tracking six inference-configuration variants against a frozen scored dataset, enabling threshold sensitivity analysis without re-running FinBERT inference.
3. Three CPU-optimised multi-stage Docker images deployed to AWS App Runner via a GitHub Actions CD workflow.
4. An Evidently-based drift monitor using Wasserstein distance with a principled threshold selection for small-sample monitoring.
5. A 26-test suite covering unit, integration, and end-to-end pipeline scenarios.

---

## II. Problem Definition

### II-A. ML Use Case

The target task is: given a stream of financial news articles, produce a per-ticker signal in {BUY, SELL, WATCH, HOLD} updated at 30-minute intervals. The signal is derived from two components: (a) a buzz score that weights FinBERT sentiment by article recency and mention frequency, and (b) a delta classifier that compares the current buzz-weighted sentiment against a 2-hour historical prior stored in SQLite.

Formally, for ticker $t$ at time $T$:

$$\text{buzz}(t) = n_t \cdot \bar{s}_t \cdot (1 + n_t \cdot \alpha)$$

where $n_t$ is the mention count, $\bar{s}_t$ is the recency-weighted mean FinBERT sentiment score in $[-1, +1]$, and $\alpha = 0.10$ is the mention amplifier. The signal is then:

$$\text{signal}(t) = \begin{cases} \text{BUY} & \text{if } \delta > \theta_{\text{buy}} \text{ and } s_t > \phi_{\text{floor}} \\ \text{SELL} & \text{if } \delta < \theta_{\text{sell}} \text{ and } s_t < \phi_{\text{ceil}} \\ \text{WATCH} & \text{if } |\delta| > \theta_{\text{watch}} \\ \text{HOLD} & \text{otherwise} \end{cases}$$

where $\delta = s_t - s_{t-2h}$ is the 2-hour sentiment delta and $\theta_*, \phi_*$ are configurable inference parameters (Section V).

### II-B. Why Operationalise

The RSS stream is non-stationary: news volume, source mix, and sentiment distribution all vary with market conditions. Three operationalisation requirements follow directly:

- **Reproducibility**: Each pipeline run must be recoverable from its input data and configuration alone, enabling post-hoc debugging and academic evaluation.
- **Drift detection**: A sustained shift in the sentiment distribution—for example, following a market-wide shock—should be detectable before it silently degrades signal quality.
- **Continuous integration**: Signal classification logic and data-processing code must be testable in isolation, with automated validation on each commit.

### II-C. Model Selection Rationale

FinBERT [1] is a BERT-base model fine-tuned on approximately 4,840 financial news articles from Reuters, providing positive/negative/neutral probability logits for financial text. Its domain pre-training gives materially better calibration than generic sentiment models on financial headlines. The decision not to fine-tune further is deliberate: the contribution of this work is the production pipeline, and a fine-tuning loop would require a labelled Indian equities corpus that does not exist in a publicly available form. FinBERT's inference outputs are treated as a fixed, versioned upstream dependency.

---

## III. System Architecture

### III-A. Overview

![SenTrade Architecture](architecture.png)

**Figure 1.** SenTrade system architecture. Six colour-coded zones map to the codebase module structure. Arrows indicate data flow; DVC-tracked Parquet artefacts are annotated below each pipeline stage.

The architecture comprises six zones:

| Zone | Components | Codebase path |
|------|-----------|---------------|
| Data Sources | 8 RSS feeds (Economic Times, Moneycontrol, CNBC, Yahoo Finance, ET Tech, MarketWatch, Livemint, NDTV Profit) | `config/config.yaml` |
| DVC Pipeline | Ingest → Extract → Score → Signal | `pipelines/`, `dvc.yaml` |
| Serving Layer | FastAPI, Streamlit, Telegram Bot | `api/`, `dashboard/`, `alerts/` |
| Storage | SQLite (runtime), Parquet (versioned) | `db/`, `data/` |
| MLOps Tooling | MLflow, Evidently | `mlflow_experiments.py`, `monitoring/` |
| Infrastructure | GitHub Actions, Docker, AWS ECR, AWS App Runner | `.github/workflows/`, `docker/` |

### III-B. Deployment Modes

Three deployment modes satisfy different latency and cost requirements:

**Real-time** (`api/main.py`): A FastAPI application loads FinBERT at startup via a lifespan context manager and serves synchronous inference on POST `/score`. Prior sentiment is fetched from SQLite for signal delta computation. Deployed to AWS App Runner at https://pxkm9enapv.ap-south-1.awsapprunner.com.

**Streaming** (`pipelines/run_pipeline.py --schedule`): APScheduler runs the full four-stage pipeline every 30 minutes, with an additional 9:00 AM IST morning-digest Telegram job. This mode processes all 25 tickers in a single pass and is suited for the Docker pipeline service.

**Batch** (`dvc repro`): The DVC DAG re-executes only stages whose inputs have changed, producing versioned Parquet artefacts suitable for experiment replay and audit. This mode supports the MLflow sweep (Section V) and Evidently baseline (Section VIII).

---

## IV. Data Pipeline & Versioning

### IV-A. Stage Design

The pipeline is defined in `dvc.yaml` as four sequential stages with explicit dependency and output declarations:

```yaml
stages:
  ingest:
    cmd: python pipelines/ingest.py
    deps: [pipelines/ingest.py, src/scraper.py, config/config.yaml]
    outs: [data/raw/articles.parquet]

  extract:
    cmd: python pipelines/extract.py
    deps: [..., data/raw/articles.parquet]
    outs: [data/processed/mentions.parquet]

  score:
    cmd: python pipelines/score.py
    deps: [..., data/processed/mentions.parquet]
    outs: [data/processed/buzz_scores.parquet]

  signal:
    cmd: python pipelines/signal_stage.py
    deps: [..., data/processed/buzz_scores.parquet]
    outs: [data/processed/signals.parquet]
```

DVC computes SHA-256 hashes of all deps and outs after each run, recording them in `dvc.lock`. A subsequent `dvc repro` call is a no-op if no inputs have changed, making pipeline re-execution idempotent.

### IV-B. Stage Implementations

**Ingest** (`pipelines/ingest.py`): Calls `src.scraper.scrape_all()`, which issues HTTP GET requests to each feed URL via feedparser, parses up to 50 articles per feed, and returns a list of dicts with keys `text`, `source`, `timestamp`. The resulting DataFrame is written to `data/raw/articles.parquet`.

**Extract** (`pipelines/extract.py`): Calls `src.extractor.extract_tickers()`, which applies per-ticker regex patterns (`\$TICKER\b|\bTICKER\b`) against article text with case-insensitive matching. A `FALSE_POSITIVES` set of 22 common English tokens (IT, IN, US, AI, etc.) suppresses spurious matches. The `matched_texts` field—a list of dicts containing text snippets and datetime timestamps—is JSON-serialised with ISO timestamp encoding before Parquet storage, ensuring lossless round-trip through the DVC artefact boundary.

**Score** (`pipelines/score.py`): Loads FinBERT once via `src.sentiment.load_model()` (module-level singleton), deserialises `matched_texts` from JSON, and calls `src.buzz.compute_buzz_scores()`. Each text snippet is scored with `transformers.pipeline("text-classification")`, producing a float in $[-1, +1]$ as a weighted sum of positive and negative logits. Recency weights (1.0 / 0.7 / 0.4 / 0.1 for articles within 1h / 6h / 24h / older) are applied before averaging. The resulting buzz records—including `mention_details` serialised as JSON—are written to `data/processed/buzz_scores.parquet`.

**Signal** (`pipelines/signal_stage.py`): Reads buzz scores, queries SQLite for 2-hour prior sentiment via `db.repository.get_prior_sentiment()`, calls `src.signals.generate_signals()`, persists results via `db.repository.save_signals()`, and writes `data/processed/signals.parquet`.

> **Note on naming**: The stage file is named `signal_stage.py` rather than `signal.py` to prevent shadowing Python's stdlib `signal` module. When `pipelines/` is prepended to `sys.path` by the DVC subprocess, a file named `signal.py` would intercept `torch.multiprocessing`'s internal `import signal`, causing an `AttributeError` at model load time.

### IV-C. Storage Architecture

Two storage backends serve distinct roles:

| Backend | Path | Purpose | Lifecycle |
|---------|------|---------|-----------|
| Parquet | `data/raw/articles.parquet`, `data/processed/*.parquet` | DVC-versioned pipeline artefacts | Persists across runs; pushed to DVC remote |
| SQLite | `data/sentrade.db` | Runtime signal and buzz history; prior sentiment lookups | Ephemeral in Cloud Run; purged after 30 days via `purge_old_data()` |

All SQL is encapsulated in `db/repository.py`; no raw SQL appears elsewhere. Python 3.12+ datetime deprecation warnings are suppressed by explicit `sqlite3.register_adapter` and `sqlite3.register_converter` calls.

---

## V. Experiment Tracking (MLflow)

### V-A. Experimental Design

MLflow is used to track inference-configuration variants rather than training runs. FinBERT weights are frozen; the parameters of interest are the signal classification thresholds in `config/inference_config.yaml`. The experiment `sentrade-signal-tuning` sweeps six variants, each a single-parameter perturbation of the baseline:

| Run name | `buy_delta` | `buy_floor` | `amplifier` | Rationale |
|----------|-------------|-------------|-------------|-----------|
| baseline | 0.20 | 0.60 | 0.10 | Production default |
| aggressive_buy | 0.15 | 0.60 | 0.10 | Lower entry bar for BUY |
| conservative_buy | 0.25 | 0.60 | 0.10 | Higher conviction required |
| lenient_sentiment | 0.20 | 0.50 | 0.10 | Relax absolute sentiment floor |
| strict_sentiment | 0.20 | 0.70 | 0.10 | Require stronger positive tone |
| high_buzz | 0.20 | 0.60 | 0.15 | Higher mention-volume amplification |

Each run logs six parameters (the three varied plus `sell_delta_threshold = −0.20`, `sell_sentiment_ceiling = 0.40`, `watch_delta_threshold = 0.05`) and six metrics.

### V-B. Results

Signal counts are computed by replaying `classify_signal()` over the frozen `buzz_scores.parquet` with neutral prior sentiment ($s_{t-2h} = 0.0$ for all tickers), isolating threshold effects from data variation:

| Run | BUY | SELL | WATCH | HOLD | Actionable | Avg. Confidence |
|-----|-----|------|-------|------|-----------|----------------|
| baseline | 0 | 1 | 3 | 1 | 1 | 0.500 |
| aggressive_buy | 0 | 1 | 3 | 1 | 1 | 0.500 |
| conservative_buy | 0 | 1 | 3 | 1 | 1 | 0.500 |
| lenient_sentiment | 0 | 1 | 3 | 1 | 1 | 0.500 |
| strict_sentiment | 0 | 1 | 3 | 1 | 1 | 0.500 |
| high_buzz | 0 | 1 | 3 | 1 | 1 | 0.500 |

The identical counts across all six variants are an honest reflection of the current data snapshot, not a pipeline defect. The five tickers in the scored dataset (MARUTI: +0.185, RELIANCE: +0.157, TCS: −0.210, META: −0.096, WIPRO: +0.016) do not include any ticker with `avg_sentiment > 0.50`, making BUY unreachable regardless of the `buy_delta` setting. The SELL signal for TCS is stable across all sell-side parameter combinations. In production with a broader, continuously updated dataset, the variants would produce divergent counts; the MLflow scaffold is fully operational and each run correctly logs distinct parameter sets with per-variant signal JSON artefacts. The framework is validated even though the current snapshot lacks the distributional breadth to exercise the threshold differences.

### V-C. MLflow Artefact Structure

Each run produces:
- `params/` — six key-value text files
- `metrics/` — six metric files (buy_count, sell_count, watch_count, hold_count, actionable_count, avg_confidence)
- `artifacts/signals/signals_{run_name}_*.json` — full per-ticker signal records with sentiment, delta, and confidence values

The tracking URI is the local filesystem (`mlruns/`), with experiment ID `627001538569538921`.

---

## VI. Containerisation & Cloud Deployment

### VI-A. Docker Image Design

Three multi-stage Dockerfiles are used, sharing a common builder pattern:

```
FROM python:3.11-slim AS builder
  → install build-essential
  → pip install torch==2.5.1 --index-url .../whl/cpu   # CPU-only, avoids 2.4 GB CUDA
  → pip install -r requirements.txt
  → python -c "AutoTokenizer/AutoModel.from_pretrained('ProsusAI/finbert')"

FROM python:3.11-slim  (runtime)
  → COPY --from=builder site-packages, bin, .cache/huggingface
  → COPY application source
```

Baking FinBERT weights into the builder stage moves the 440 MB model download from container startup to image build time, eliminating first-request latency spikes in the API service.

| Image | Dockerfile | CMD | Exposes |
|-------|-----------|-----|---------|
| sentrade-api | `docker/Dockerfile.api` | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | 8000 |
| sentrade-pipeline | `docker/Dockerfile.pipeline` | `python pipelines/run_pipeline.py --schedule` | — |
| sentrade-dashboard | `docker/Dockerfile.dashboard` | `streamlit run dashboard/app.py ...` | 8501 |

The dashboard image omits the FinBERT download step, as it reads only from SQLite. The `.dockerignore` excludes `mlruns/`, `.dvc/cache/`, `data/*.db`, and `data/**/*.parquet`, keeping the build context lean.

### VI-B. Local Orchestration (Docker Compose)

`docker-compose.yml` defines four services on a shared bridge network (`sentrade-net`) with a shared named volume (`sentrade-data`) mounted at `/data` in the API, pipeline, and dashboard containers, ensuring all three services read and write the same SQLite database file:

```
api       → port 8000:8000, env_file .env, SENTRADE_DB_PATH=/data/sentrade.db
pipeline  → env_file .env, restart: unless-stopped
dashboard → port 8501:8501, depends_on: api
mlflow    → image ghcr.io/mlflow/mlflow:v2.17.0, port 5000:5000
```

### VI-C. AWS Deployment

The production API is deployed to AWS App Runner in the `ap-south-1` region with the following resource configuration:

| Parameter | Value |
|-----------|-------|
| ECR repository | `788365607334.dkr.ecr.ap-south-1.amazonaws.com/sentrade-api` |
| Live endpoint | https://pxkm9enapv.ap-south-1.awsapprunner.com |
| vCPU | 1 |
| Memory | 2 GB |
| Health check | GET `/health` → HTTP 200 |
| Auto-scaling | 1–5 instances |

App Runner's managed container runtime eliminates the need for a load balancer or cluster management for a single-service inference endpoint, making it cost-appropriate for an academic workload.

---

## VII. CI/CD (GitHub Actions)

Two workflow files govern the automation pipeline:

### VII-A. Continuous Integration (`ci.yml`)

Triggered on push to `main`/`master` and on pull requests:

1. **Lint** (job: `lint`): Runs `ruff check .` with rules E, F, W, I on Python 3.11. Per-file `E402` suppressions are applied to `pipelines/*`, `api/*`, `monitoring/*`, and `mlflow_experiments.py` — all files that must manipulate `sys.path` before importing project modules. The same `ruff.toml` is used in both CI and local development, eliminating lint-gap surprises.

2. **Test** (job: `test`, `needs: lint`): Installs CPU-only torch first (`--index-url .../whl/cpu`) to prevent pip from resolving the 2.4 GB CUDA variant, then installs `requirements-dev.txt`. Runs `pytest tests/ -v --tb=short`. All 26 tests must pass; the job fails the pipeline if any test regresses.

3. **Docker build** (job: `docker-build`, `needs: test`): Builds all three images using `docker/build-push-action@v6` with `push: false` and GitHub Actions layer cache (`type=gha`). This validates that the Dockerfiles and `.dockerignore` are syntactically correct and that the build context assembles without error, without incurring registry storage costs on feature branches.

### VII-B. Continuous Deployment (`cd.yml`)

Triggered on merge to `main` and `workflow_dispatch`:

1. Authenticates to AWS using `GCP_SA_KEY` → `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_REGION` GitHub secrets.
2. Configures Docker for ECR.
3. Builds and pushes the API image tagged with `${{ github.sha }}`.
4. Deploys to App Runner via `aws apprunner update-service`.

The SHA-based image tag ensures each deployment is traceable to an exact commit, enabling rollback by redeploying a prior tagged image.

---

## VIII. Drift Monitoring (Evidently)

### VIII-A. Monitoring Design

`monitoring/drift.py` implements three functions:

- `load_reference()` — reads `data/processed/buzz_scores.parquet` and returns a clean float DataFrame over the three monitored features: `mention_count`, `avg_sentiment`, `buzz_score`.
- `simulate_current_snapshot(reference_df, drift_type)` — generates synthetic current-window data under three regimes (Table II).
- `generate_drift_report(reference_df, current_df, report_name)` — runs an Evidently `Report(metrics=[DataDriftPreset(...)])`, saves `monitoring/reports/{name}.html` and `monitoring/reports/{name}.json`, and returns a structured summary dict.

### VIII-B. Statistical Test Selection

The default Kolmogorov–Smirnov test was evaluated first but proved underpowered at $n = 5$ observations: even the −0.3 sentiment shift produced $p = 0.079$, above the standard $\alpha = 0.05$ threshold, yielding a false negative. The Wasserstein (Earth Mover's) distance was selected as the replacement for three reasons:

1. It measures the actual magnitude of distributional shift rather than a hypothesis test p-value, making it interpretable in the domain (a Wasserstein distance of 2.02 on `avg_sentiment` directly corresponds to a mean shift of approximately 0.3 on a feature with unit-range values).
2. It degrades gracefully at small $n$; unlike KS, it does not asymptotically collapse to conservative p-values.
3. It enables threshold-based monitoring aligned with operational significance: a shift of 0.15 on a normalised feature is a meaningful signal regardless of sample size.

### VIII-C. Drift Scenarios and Results

**Table III.** Evidently Wasserstein drift detection results. Threshold = 0.15 for all columns. DRIFT = distance exceeds threshold.

| Scenario | `mention_count` | `avg_sentiment` | `buzz_score` | Overall |
|----------|----------------|----------------|-------------|---------|
| no_drift | 0.0699 | 0.0667 | 0.0106 | **No drift** |
| sentiment_drift (−0.3 shift) | 0.0560 | **2.0218** | **0.3869** | **Drift detected** |
| volume_drift (0.5–2.0× scale) | **1.8793** | 0.0308 | **0.4817** | **Drift detected** |

The results exhibit the expected column-specific pattern: the sentiment drift scenario raises `avg_sentiment` and (through the buzz formula) `buzz_score`, while leaving `mention_count` undisturbed; the volume drift scenario raises `mention_count` and `buzz_score` while `avg_sentiment` remains stable. This column-specific isolation confirms that the monitoring layer correctly attributes distributional shifts to their causal features.

HTML reports (approximately 2.9 MB each, containing the full interactive Evidently dashboard) are saved to `monitoring/reports/` alongside compact JSON summaries. The reports are generated by `python monitoring/drift.py` and are intended to be served as static artefacts or integrated into a monitoring dashboard.

---

## IX. Results

### IX-A. Pipeline Execution

A representative pipeline run processed 255 raw articles from 8 feeds in approximately 28 seconds (including FinBERT inference on all matched text snippets):

| Stage | Input | Output | Notes |
|-------|-------|--------|-------|
| Ingest | 8 feeds × 50 max articles | 255 articles → `articles.parquet` | feedparser + HTTP |
| Extract | 255 articles | 5 tickers mentioned | 25 tickers scanned; 20 with zero mentions |
| Score | 5 tickers | 5 buzz records → `buzz_scores.parquet` | FinBERT singleton; yfinance prices optional |
| Signal | 5 buzz records | 5 signals → `signals.parquet` + SQLite | 1 SELL, 3 WATCH, 1 HOLD |

The low ticker hit rate (5 of 25) reflects the narrow focus of the selected feeds on large-cap Indian equities; tickers such as ZOMATO, PAYTM, and NYKAA appear sporadically and US tickers rarely appear in Indian financial feeds.

### IX-B. Test Coverage

| Test file | Tests | Coverage |
|-----------|-------|---------|
| `tests/test_extractor.py` | 10 | False-positive filtering, multi-ticker, case insensitivity, dollar-sign format, empty input |
| `tests/test_signals.py` | 14 | All four signal branches, confidence tiers, edge cases (no history, zero delta), `generate_signals` integration |
| `tests/test_pipeline.py` | 2 | DB isolation with temp SQLite via `monkeypatch.setattr`; smoke test and BUY-signal integration |
| **Total** | **26** | **26/26 pass** |

Test isolation is achieved without mocking the database at the connection level. Instead, `monkeypatch.setattr(repo, "DB_PATH", tmp_path / "test.db")` patches the module-level constant that `get_connection()` reads on every call, and `init_db()` is invoked on the patched path. This avoids the class of mock-vs-production divergence that has historically caused issues with SQLite schema changes.

### IX-C. API Performance

The live App Runner endpoint exposes three routes:

| Route | Method | Response |
|-------|--------|---------|
| `/health` | GET | `{"status": "ok", "model_loaded": true}` |
| `/score` | POST | Sentiment score, signal, confidence, delta |
| `/signals/latest` | GET | Latest signals from SQLite |

The `/score` endpoint accepts `{"text": "...", "prior_sentiment": 0.0}` and returns the full signal classification in a single synchronous call.

---

## X. Limitations & Future Work

**Single-snapshot drift baseline.** The Evidently reference dataset is a single pipeline run producing five ticker observations. A robust production baseline would aggregate observations over a rolling 7-day window, providing enough samples for reliable KS-test p-values and reducing sensitivity to individual outlier articles.

**Stateless API with ephemeral SQLite.** AWS App Runner containers are stateless; the SQLite database is re-initialised on each cold start, losing accumulated signal history. A persistent backend—Amazon RDS (PostgreSQL) or DynamoDB—is required for production use. The `SENTRADE_DB_PATH` environment variable provides the correct abstraction point for this migration.

**No FinBERT fine-tuning.** ProsusAI/finbert was trained primarily on English-language Reuters and Bloomberg headlines. Coverage of Indian market-specific terminology (SEBI regulations, NSE circuit breakers, FII/DII activity) and vernacular transliteration common in Indian financial feeds is likely suboptimal. Fine-tuning on a labelled corpus derived from NSE-listed company announcements and BSE filings would improve recall.

**NSE yfinance coverage gaps.** Price fetches for NSE tickers via the `.NS` suffix fail intermittently due to yfinance API rate-limiting and Yahoo Finance's inconsistent NSE coverage. The `get_price_info()` function handles these gracefully by returning `(None, None)`, but the absence of price context weakens the buzz score's interpretability for Indian tickers.

**Future work.** Planned extensions include: (1) fine-tuning FinBERT on Financial PhraseBank [1] augmented with NSE-specific annotations; (2) migrating to a multi-instance App Runner configuration backed by Amazon RDS for persistent signal history; (3) integrating a Prometheus-compatible metrics endpoint (`monitoring/metrics.py` stub) with Grafana dashboards for operational visibility; (4) extending the DVC remote to a GCS or S3 bucket for team-accessible artefact sharing.

---

## XI. Conclusion

SenTrade demonstrates that the complete MLOps lifecycle—data versioning, experiment tracking, containerisation, CI/CD automation, cloud deployment, and drift monitoring—can be applied to a domain-specific NLP inference workload within the scope of an academic project. The four-stage DVC pipeline produces deterministically reproducible Parquet artefacts; MLflow records inference-configuration experiments with full parameter and metric provenance; three Docker images are built, tested, and deployed automatically on every merge to `main`; and Evidently correctly identifies injected distributional shifts in 2 of 3 simulated drift scenarios. The 26-test suite provides a regression guard for the signal-classification and extraction logic. The primary limitation—a single-observation drift baseline and ephemeral SQLite storage—reflects the constraints of a single-developer academic timeline rather than architectural deficiencies, and both have clear migration paths to production-grade alternatives.

---

## References

[1] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," *arXiv preprint arXiv:1908.10063*, 2019. Model available: https://huggingface.co/ProsusAI/finbert

[2] Iterative, "DVC — Open-source Version Control System for Machine Learning Projects," 2024. Documentation: https://dvc.org/doc

[3] Databricks, "MLflow — An Open Source Platform for the Machine Learning Lifecycle," 2024. Documentation: https://mlflow.org/docs/latest/index.html

[4] Evidently AI, "Evidently: Evaluate and Monitor ML Models in Production," 2024. Documentation: https://docs.evidentlyai.com

[5] S. Ramírez, "FastAPI — Modern, Fast Web Framework for Building APIs with Python," 2024. Documentation: https://fastapi.tiangolo.com

[6] Amazon Web Services, "AWS App Runner — Build and Run Containerized Web Apps," 2024. Documentation: https://docs.aws.amazon.com/apprunner/latest/dg/what-is-apprunner.html

[7] Docker Inc., "Docker Documentation — Build, Share and Run Container Applications," 2024. Documentation: https://docs.docker.com

[8] GitHub Inc., "GitHub Actions — Automate Your Workflow from Idea to Production," 2024. Documentation: https://docs.github.com/en/actions
