"""Real-time inference API — FastAPI service for on-demand sentiment scoring.

Deployment: Docker container on GCP Cloud Run (real-time mode).

Endpoints:
    POST /score          — score a single text string, return sentiment + signal
    GET  /health         — liveness probe for Cloud Run
    GET  /signals/latest — latest signals from DB (read-only dashboard API)

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8080
"""
import sys
from pathlib import Path

# Ensure project root is importable when launched as uvicorn api.main:app
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.sentiment import get_sentiment_score, load_model
from src.signals import classify_signal, compute_confidence, load_inference_config


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FinBERT once at startup; release on shutdown."""
    load_model()
    yield


app = FastAPI(
    title="SenTrade Inference API",
    version="1.0.0",
    description="Real-time FinBERT sentiment scoring and signal classification.",
    lifespan=lifespan,
)


# ── Request / Response models ─────────────────────────────────────────────────

class ScoreRequest(BaseModel):
    text: str
    ticker: str = ""
    prior_sentiment: Optional[float] = None  # if provided, a signal is computed


class ScoreResponse(BaseModel):
    ticker: str
    sentiment_score: float
    signal: Optional[str] = None
    delta: Optional[float] = None
    confidence: Optional[str] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe — Cloud Run requires HTTP 200 to mark the instance healthy."""
    return {"status": "ok", "model": "ProsusAI/finbert"}


@app.post("/score", response_model=ScoreResponse)
def score(payload: ScoreRequest):
    """Score a news headline or text snippet.

    If prior_sentiment is supplied, also classifies the signal (BUY/SELL/WATCH/HOLD).
    """
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="text field cannot be empty")

    sentiment = get_sentiment_score(payload.text)

    signal = None
    delta = None
    confidence = None

    if payload.prior_sentiment is not None:
        cfg = load_inference_config()
        signal, delta = classify_signal(
            sentiment, payload.prior_sentiment, cfg["signal_thresholds"]
        )
        confidence = compute_confidence(1)  # single article, minimum confidence

    return ScoreResponse(
        ticker=payload.ticker,
        sentiment_score=sentiment,
        signal=signal,
        delta=delta,
        confidence=confidence,
    )


@app.get("/signals/latest")
def latest_signals():
    """Return the most recent signal per ticker from the database."""
    from db.repository import get_latest_signals_per_ticker
    return get_latest_signals_per_ticker()
