"""Unit tests for src/extractor.py."""
from datetime import datetime

from src.extractor import extract_tickers

_WATCHLIST = {
    "indian": ["RELIANCE", "TCS", "INFY"],
    "us": ["AAPL", "TSLA", "NVDA"],
}

_TS = datetime(2024, 1, 1, 10, 0, 0)


def _make_article(text):
    return {"text": text, "timestamp": _TS, "source": "Test Feed", "url": ""}


def test_single_mention_detected():
    articles = [_make_article("AAPL hits all-time high today")]
    result = extract_tickers(articles, _WATCHLIST)
    assert "AAPL" in result
    assert result["AAPL"]["mention_count"] == 1


def test_multiple_mentions_same_ticker():
    articles = [_make_article("TSLA rally continues. TSLA up 5%.")]
    result = extract_tickers(articles, _WATCHLIST)
    assert result["TSLA"]["mention_count"] == 2


def test_dollar_sign_format_detected():
    articles = [_make_article("$NVDA earnings beat expectations")]
    result = extract_tickers(articles, _WATCHLIST)
    assert "NVDA" in result


def test_unlisted_ticker_not_in_result():
    articles = [_make_article("AMZN stock drops sharply")]
    result = extract_tickers(articles, _WATCHLIST)
    # AMZN is not in watchlist
    assert "AMZN" not in result


def test_zero_mention_tickers_excluded():
    articles = [_make_article("The market was quiet today")]
    result = extract_tickers(articles, _WATCHLIST)
    assert len(result) == 0


def test_false_positive_filtered():
    # "IT" and "IN" are in FALSE_POSITIVES — should never match as tickers
    articles = [_make_article("IT sector IN India sees growth")]
    result = extract_tickers(articles, _WATCHLIST)
    assert "IT" not in result
    assert "IN" not in result


def test_matched_text_snippet_stored():
    articles = [_make_article("RELIANCE reports strong quarterly results")]
    result = extract_tickers(articles, _WATCHLIST)
    assert len(result["RELIANCE"]["matched_texts"]) == 1
    assert "RELIANCE" in result["RELIANCE"]["matched_texts"][0]["text"]


def test_multiple_tickers_same_article():
    articles = [_make_article("AAPL and TSLA both rose sharply today")]
    result = extract_tickers(articles, _WATCHLIST)
    assert "AAPL" in result
    assert "TSLA" in result


def test_case_insensitive_match():
    articles = [_make_article("aapl shares climbed")]
    result = extract_tickers(articles, _WATCHLIST)
    assert "AAPL" in result


def test_empty_articles_returns_empty():
    result = extract_tickers([], _WATCHLIST)
    assert result == {}
