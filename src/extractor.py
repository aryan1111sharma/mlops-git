import logging
import re

logger = logging.getLogger(__name__)

# Common short tokens that are valid English words, not tickers.
FALSE_POSITIVES = {
    "I", "A", "IT", "IN", "AT", "BE", "BY", "OR", "SO", "GO", "AM",
    "PM", "ET", "US", "TO", "ON", "OF", "IS", "AN", "AS", "NO", "DO",
    "UP", "MY", "WE", "HE", "ME", "IF", "IQ", "OK", "TV", "AI", "ML"
}


def extract_tickers(articles, watchlist):
    """Return dict of ticker → {mention_count, matched_texts} for every article."""
    all_tickers = watchlist.get("indian", []) + watchlist.get("us", [])

    results = {
        ticker: {"ticker": ticker, "mention_count": 0, "matched_texts": []}
        for ticker in all_tickers
    }

    for article in articles:
        text = article["text"]
        timestamp = article["timestamp"]
        source = article["source"]

        for ticker in all_tickers:
            if ticker in FALSE_POSITIVES:
                continue

            pattern = r'(\$' + re.escape(ticker) + r'\b|\b' + re.escape(ticker) + r'\b)'
            matches = re.findall(pattern, text, re.IGNORECASE)

            if matches:
                results[ticker]["mention_count"] += len(matches)
                results[ticker]["matched_texts"].append({
                    "text": text[:300],
                    "source": source,
                    "timestamp": timestamp,
                })

    mentioned = {k: v for k, v in results.items() if v["mention_count"] > 0}
    logger.info(f"Tickers mentioned: {list(mentioned.keys())}")
    return mentioned
