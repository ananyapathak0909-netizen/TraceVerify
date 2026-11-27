
"""
TraceVerify: Live News Fetcher

Retrieves recent news articles from the GDELT DOC 2.0 API.
This module discovers articles; it does not verify their claims.
"""

from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json

from config import (
    GDELT_API_URL,
    NEWS_DEFAULT_LIMIT,
    NEWS_MAX_LIMIT,
    NEWS_LOOKBACK_HOURS,
)


class NewsFetcher:
    """Fetches recent news articles from GDELT."""

    def __init__(self, timeout=15):
        self.timeout = timeout

    def fetch(self, query="latest breaking news", limit=None):
        """Return recent articles matching a search query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        limit = NEWS_DEFAULT_LIMIT if limit is None else limit

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Limit must be a positive integer.")

        limit = min(limit, NEWS_MAX_LIMIT)

        params = {
            "query": query.strip(),
            "mode": "ArtList",
            "format": "json",
            "maxrecords": limit,
            "sort": "DateDesc",
            "timespan": f"{NEWS_LOOKBACK_HOURS}h",
        }

        url = f"{GDELT_API_URL}?{urlencode(params)}"

        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; TraceVerify/1.0)",
                
            }
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            if getattr(exc, "code", None) == 429:
                raise RuntimeError(
                    "GDELT rate limit reached. Please wait before retrying."
                ) from exc
            raise RuntimeError(
                f"Unable to retrieve live news: {exc}"
            ) from exc

        articles = payload.get("articles", [])
        results = []

        cutoff = datetime.now(timezone.utc) - timedelta(
            hours=NEWS_LOOKBACK_HOURS
        )

        for article in articles:
            date_string = article.get("seendate", "")

            try:
                published_at = datetime.strptime(
                    date_string, "%Y%m%dT%H%M%SZ"
                ).replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                continue

            # Enforce the requested recency window.
            if published_at < cutoff or published_at > datetime.now(timezone.utc):
                continue

            results.append({
                "title": article.get("title", ""),
                "url": article.get("url", ""),
                "domain": article.get("domain", ""),
                "source_country": article.get("sourcecountry", ""),
                "language": article.get("language", ""),
                "published_at": published_at.isoformat(),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "source_type": "live_news",
            })

        return results
