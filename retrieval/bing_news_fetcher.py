
"""Claim-specific news retrieval using Bing News RSS."""

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

import feedparser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class BingNewsFetcher:
    """Search Bing News RSS for articles related to a claim."""

    BASE_URL = "https://www.bing.com/news/search"
    USER_AGENT = "Mozilla/5.0 (compatible; TraceVerify/1.0)"

    def __init__(self, timeout: int = 15, cache_seconds: int = 300):
        if timeout <= 0 or cache_seconds < 0:
            raise ValueError("Invalid timeout or cache duration.")

        self.timeout = timeout
        self.cache_seconds = cache_seconds
        self._cache = {}

    @staticmethod
    def _clean_query(query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must not be empty.")

        return re.sub(r"\s+", " ", query).strip()

    @staticmethod
    def _resolve_url(url: str) -> str:
        """Unwrap Bing redirect links when they contain a destination URL."""
        try:
            parsed = urlparse(url)
            if parsed.hostname and parsed.hostname.endswith("bing.com"):
                destination = parse_qs(parsed.query).get("url", [])
                if destination:
                    candidate = destination[0]
                    target = urlparse(candidate)
                    if target.scheme in ("http", "https") and target.hostname:
                        return candidate
        except (ValueError, TypeError):
            pass

        return url

    @staticmethod
    def _parse_date(entry: Any) -> str:
        parsed = entry.get("published_parsed")

        if not parsed:
            return ""

        try:
            return datetime(*parsed[:6], tzinfo=timezone.utc).isoformat()
        except (TypeError, ValueError):
            return ""

    def fetch(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Return news article metadata for a specific claim."""
        query = self._clean_query(query)

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise ValueError("Limit must be an integer.")

        if not 1 <= limit <= 50:
            raise ValueError("Limit must be between 1 and 50.")

        cache_key = (query.lower(), limit)
        cached = self._cache.get(cache_key)

        if cached and time.time() - cached["time"] < self.cache_seconds:
            return [article.copy() for article in cached["articles"]]

        params = {
            "q": query,
            "format": "rss",
        }
        url = self.BASE_URL + "?" + urlencode(params)
        request = Request(
            url,
            headers={"User-Agent": self.USER_AGENT},
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                feed_data = response.read()

            feed = feedparser.parse(feed_data)

            if feed.bozo and not feed.entries:
                raise ValueError("Bing returned an invalid RSS feed.")

            articles = []
            seen_urls = set()

            for entry in feed.entries:
                raw_url = entry.get("link", "")
                article_url = self._resolve_url(raw_url)

                if not article_url:
                    continue

                parsed_url = urlparse(article_url)

                if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
                    continue

                if article_url in seen_urls:
                    continue

                seen_urls.add(article_url)

                articles.append({
                    "article_id": entry.get("id", article_url),
                    "title": entry.get("title", "").strip(),
                    "url": article_url,
                    "domain": parsed_url.hostname.lower(),
                    "source_name": entry.get("source", {}).get("title", ""),
                    "summary": entry.get("summary", ""),
                    "published_at": self._parse_date(entry),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "source_type": "bing_news",
                })

                if len(articles) >= limit:
                    break

            self._cache[cache_key] = {
                "time": time.time(),
                "articles": articles,
            }

            return [article.copy() for article in articles]

        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            logger.warning("Bing News search failed: %s", exc)
            return []

        except Exception:
            logger.exception("Unexpected Bing News retrieval error.")
            return []
