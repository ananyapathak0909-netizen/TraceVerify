
"""
TraceVerify: Article Text Extraction

Downloads public article pages and extracts their main readable content.
Headlines and RSS summaries are never treated as verified evidence.
"""

import logging
from typing import Any, Dict, Optional
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import trafilatura


logger = logging.getLogger(__name__)


class ArticleExtractor:
    """Extracts readable article text from public web pages."""

    def __init__(
        self,
        timeout: int = 15,
        max_bytes: int = 3_000_000,
        min_text_length: int = 200,
    ):
        if timeout <= 0:
            raise ValueError("Timeout must be positive.")
        if max_bytes <= 0:
            raise ValueError("Maximum response size must be positive.")
        if min_text_length <= 0:
            raise ValueError("Minimum text length must be positive.")

        self.timeout = timeout
        self.max_bytes = max_bytes
        self.min_text_length = min_text_length

    @staticmethod
    def _validate_url(url: str) -> None:
        """Allow only HTTP and HTTPS URLs with a valid hostname."""

        if not isinstance(url, str) or not url.strip():
            raise ValueError("Article URL must be a non-empty string.")

        parsed = urlparse(url.strip())

        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Only valid HTTP and HTTPS URLs are supported.")

    def _download_html(self, url: str) -> str:
        """Download a bounded amount of HTML from an article URL."""

        self._validate_url(url)

        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; TraceVerify/1.0)",
                "Accept": "text/html,application/xhtml+xml",
            },
        )

        with urlopen(request, timeout=self.timeout) as response:
            content_type = response.headers.get("Content-Type", "").lower()

            if content_type and not (
                "text/html" in content_type
                or "application/xhtml+xml" in content_type
            ):
                raise ValueError(
                    f"Unsupported content type: {content_type}"
                )

            html_bytes = response.read(self.max_bytes + 1)

        if len(html_bytes) > self.max_bytes:
            raise ValueError("Article page exceeds the maximum download size.")

        if not html_bytes:
            raise ValueError("The article page returned an empty response.")

        return html_bytes.decode("utf-8", errors="replace")

    def extract(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract article text and metadata.

        Returns a structured record with extraction_status.
        Failed extraction records contain no evidence_text.
        """

        if not isinstance(article, dict):
            raise ValueError("Article must be a dictionary.")

        url = str(article.get("url") or "").strip()

        result = {
            **article,
            "evidence_text": "",
            "extracted_title": "",
            "author": None,
            "article_published_at": None,
            "extraction_status": "failed",
            "extraction_error": None,
        }

        try:
            html = self._download_html(url)

            text = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
            )

            if not text or len(text.strip()) < self.min_text_length:
                raise ValueError(
                    "Insufficient readable article text was extracted."
                )

            metadata = trafilatura.extract_metadata(html)

            if metadata:
                result["extracted_title"] = metadata.title or ""
                result["author"] = metadata.author or None
                result["article_published_at"] = metadata.date or None

            result["evidence_text"] = text.strip()
            result["extraction_status"] = "success"

        except Exception as exc:
            logger.warning(
                "Article extraction failed for %s: %s",
                url,
                exc,
            )
            result["extraction_error"] = str(exc)

        return result

    def extract_many(self, articles: list) -> list:
        """Extract multiple articles independently."""

        if not isinstance(articles, list):
            raise ValueError("Articles must be provided as a list.")

        results = []

        for article in articles:
            results.append(self.extract(article))

        return results
