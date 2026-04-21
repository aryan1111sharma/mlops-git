import logging
from datetime import datetime

import feedparser
import requests

logger = logging.getLogger(__name__)


def parse_feed(feed_info, max_articles=50):
    """Fetch one RSS feed and return a list of article dicts."""
    articles = []
    try:
        response = requests.get(
            feed_info["url"], timeout=10, headers={"User-Agent": "Mozilla/5.0"}
        )
        feed = feedparser.parse(response.content)

        for entry in feed.entries[:max_articles]:
            text = ""
            if hasattr(entry, "title"):
                text += entry.title + " "
            if hasattr(entry, "summary"):
                text += entry.summary

            published = datetime.now()
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                published = datetime(*entry.published_parsed[:6])

            articles.append({
                "source": feed_info["name"],
                "text": text.strip(),
                "timestamp": published,
                "url": entry.link if hasattr(entry, "link") else "",
            })

        logger.info(f"Scraped {len(articles)} articles from {feed_info['name']}")

    except Exception as e:
        logger.warning(f"Failed to scrape {feed_info['name']}: {e}")

    return articles


def scrape_all(feeds, max_articles_per_feed=50):
    """Scrape all feeds from config and return combined article list.

    Args:
        feeds: list of dicts with 'name' and 'url' keys (from config.yaml).
        max_articles_per_feed: cap per feed.
    """
    all_articles = []
    for feed in feeds:
        all_articles.extend(parse_feed(feed, max_articles_per_feed))

    logger.info(f"Total articles scraped: {len(all_articles)}")
    return all_articles
