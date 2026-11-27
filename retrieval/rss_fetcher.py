
"""
TraceVerify: RSS News Fetcher

Fetches recent articles from configured publisher RSS feeds.
RSS discovery is not fact verification.
"""

from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
import feedparser
import hashlib
import time


RSS_FEEDS = {
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
}


class RSSNewsFetcher:
    """Fetches and caches recent news articles from RSS feeds."""

    def __init__(self, timeout=15, cache_seconds=300):
        self.timeout = timeout
        self.cache_seconds = cache_seconds
        self._cache = {}

    def fetch(self, limit=15, lookback_hours=72):
        """Fetch recent articles, using cache when available."""

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Limit must be a positive integer.")

        if (
            not isinstance(lookback_hours, int)
            or isinstance(lookback_hours, bool)
            or lookback_hours < 1
        ):
            raise ValueError("Lookback hours must be a positive integer.")

        # Check cache before making network requests.
        cache_key = (limit, lookback_hours)
        now = time.time()

        cached = self._cache.get(cache_key)

        if cached and now - cached["timestamp"] < self.cache_seconds:
            return cached["articles"].copy()

        cutoff = datetime.now(timezone.utc) - timedelta(
            hours=lookback_hours
        )

        results = []
        seen_urls = set()

        for source_name, feed_url in RSS_FEEDS.items():
            request = Request(
                feed_url,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; TraceVerify/1.0)",
                    "Accept": "application/rss+xml, application/xml, text/xml",
                },
            )

            try:
                with urlopen(request, timeout=self.timeout) as response:
                    feed_content = response.read()

                feed = feedparser.parse(feed_content)

            except Exception as exc:
                print(f"RSS source unavailable ({source_name}): {exc}")
                continue

            for entry in feed.entries:
                url = entry.get("link", "").strip()
                title = entry.get("title", "").strip()

                if not url or not title or url in seen_urls:
                    continue

                published_at = None

                # Use the feed's publication date when available.
                date_struct = (
                    entry.get("published_parsed")
                    or entry.get("updated_parsed")
                )

                if date_struct:
                    try:
                        published_at = datetime.fromtimestamp(
                            time.mktime(date_struct),
                            tz=timezone.utc,
                        )
                    except (ValueError, OverflowError, OSError):
                        continue

                # Do not present undated or old articles as recent.
                if published_at is None or published_at < cutoff:
                    continue

                if published_at > datetime.now(timezone.utc):
                    continue

                seen_urls.add(url)

                results.append({
                    "article_id": hashlib.sha256(
                        url.encode("utf-8")
                    ).hexdigest()[:16],
                    "title": title,
                    "url": url,
                    "domain": "aljazeera.com",
                    "source_name": source_name,
                    "summary": entry.get("summary", ""),
                    "published_at": published_at.isoformat(),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "source_type": "rss",
                })

        results.sort(
            key=lambda item: item["published_at"],
            reverse=True,
        )

        final_results = results[:limit]

        # Store results in memory for five minutes by default.
        self._cache[cache_key] = {
            "timestamp": time.time(),
            "articles": final_results,
        }

        return final_results.copy()
