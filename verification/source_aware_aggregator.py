
"""
TraceVerify: Source-Aware Verdict Aggregation.

Reduces repeated passages from the same article to one representative,
then detects exact or near-duplicate passages across articles.

Publisher attribution is conservative:
- Known publisher domains may count toward publisher diversity.
- Archive hosts are not treated as original publishers.
- Unknown publisher attribution is not counted as an independent publisher.

This is a research prototype heuristic, not proof of editorial
independence or factual reliability.
"""

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse


class SourceAwareVerdictAggregator:
    """Aggregate NLI evidence while reducing duplicate-source influence."""

    ARCHIVE_HOSTS = {
        "web.archive.org",
        "archive.org",
        "perma.cc",
        "archive.today",
        "archive.ph",
        "ghostarchive.org",
    }

    def __init__(
        self,
        base_aggregator: Any,
        min_independent_sources: int = 2,
        duplicate_similarity_threshold: float = 0.90,
    ):
        if not callable(getattr(base_aggregator, "aggregate", None)):
            raise ValueError("base_aggregator must provide aggregate().")

        if (
            isinstance(min_independent_sources, bool)
            or not isinstance(min_independent_sources, int)
            or min_independent_sources < 1
        ):
            raise ValueError("min_independent_sources must be positive.")

        if (
            isinstance(duplicate_similarity_threshold, bool)
            or not isinstance(duplicate_similarity_threshold, (int, float))
            or not 0.0 < duplicate_similarity_threshold <= 1.0
        ):
            raise ValueError(
                "duplicate_similarity_threshold must be between 0 and 1."
            )

        self.base_aggregator = base_aggregator
        self.min_independent_sources = min_independent_sources
        self.duplicate_similarity_threshold = float(
            duplicate_similarity_threshold
        )

    @staticmethod
    def _normalize_domain(domain: str) -> Optional[str]:
        """Normalize a publisher hostname or domain."""

        if not domain:
            return None

        value = str(domain).strip().lower()

        if "://" in value:
            value = urlparse(value).hostname or ""

        value = value.split(":")[0].strip(".")

        if value.startswith("www."):
            value = value[4:]

        if not value or "." not in value:
            return None

        return value

    @classmethod
    def _publisher_domain(
        cls,
        record: Dict[str, Any],
    ) -> Optional[str]:
        """
        Return a publisher domain only when it can be identified.

        Archive-service hostnames are deliberately excluded.
        An archive URL is not proof of the original publisher.
        """

        domain = record.get("source_domain") or record.get("domain")

        if domain:
            normalized = cls._normalize_domain(str(domain))

            if normalized and normalized not in cls.ARCHIVE_HOSTS:
                return normalized

            if normalized in cls.ARCHIVE_HOSTS:
                return None

        url = record.get("source_url") or record.get("url")

        if not url:
            return None

        parsed = urlparse(str(url).strip())

        if parsed.scheme.lower() not in {"http", "https"}:
            return None

        hostname = cls._normalize_domain(parsed.hostname or "")

        if not hostname or hostname in cls.ARCHIVE_HOSTS:
            return None

        return hostname

    @staticmethod
    def _article_key(record: Dict[str, Any], index: int) -> str:
        """Identify passages belonging to the same known article."""

        article_id = record.get("article_id")

        if article_id:
            return f"article:{str(article_id).strip().lower()}"

        url = record.get("source_url") or record.get("url")

        if url:
            parsed = urlparse(str(url).strip())

            normalized_url = urlunparse((
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path.rstrip("/"),
                "",
                "",
                "",
            ))

            return f"url:{normalized_url}"

        # Unknown records remain inspectable, but are not claimed
        # to represent independently identified articles.
        return f"unknown:{index}"

    @staticmethod
    def _nli_scores(record: Dict[str, Any]) -> Dict[str, float]:
        """Read NLI scores from supported record formats."""

        scores = record.get("nli_scores", record)

        return {
            "entailment": float(scores.get("entailment", 0.0)),
            "contradiction": float(scores.get("contradiction", 0.0)),
            "neutral": float(scores.get("neutral", 0.0)),
        }

    @classmethod
    def _strength(cls, record: Dict[str, Any]) -> float:
        """Measure the strongest non-neutral NLI signal."""

        scores = cls._nli_scores(record)

        return (
            max(scores["entailment"], scores["contradiction"])
            - scores["neutral"]
        )

    @staticmethod
    def _normalized_text(record: Dict[str, Any]) -> str:
        text = str(record.get("evidence_text", "")).lower()
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _are_duplicates(
        self,
        first: Dict[str, Any],
        second: Dict[str, Any],
    ) -> bool:
        """Check whether two passages are exact or near duplicates."""

        first_text = self._normalized_text(first)
        second_text = self._normalized_text(second)

        if not first_text or not second_text:
            return False

        if first_text == second_text:
            return True

        if min(len(first_text), len(second_text)) < 100:
            return False

        similarity = SequenceMatcher(
            None,
            first_text,
            second_text,
        ).ratio()

        return similarity >= self.duplicate_similarity_threshold

    def _one_passage_per_article(
        self,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Keep the strongest NLI passage from each article."""

        article_groups = {}

        for index, record in enumerate(records):
            key = self._article_key(record, index)
            article_groups.setdefault(key, []).append(record)

        representatives = []

        for group in article_groups.values():
            strongest = max(group, key=self._strength)
            representatives.append(strongest)

        return representatives

    def _remove_duplicate_reporting(
        self,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Keep one representative from each exact/near-duplicate group.

        Text similarity cannot reliably identify every syndicated
        or paraphrased report.
        """

        independent = []

        for record in sorted(
            records,
            key=self._strength,
            reverse=True,
        ):
            duplicate = any(
                self._are_duplicates(record, existing)
                for existing in independent
            )

            if not duplicate:
                independent.append(record)

        return independent

    def aggregate(
        self,
        evidence_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return a source-aware verdict using the baseline aggregator."""

        if not isinstance(evidence_records, list):
            raise ValueError("evidence_records must be a list.")

        if not all(isinstance(item, dict) for item in evidence_records):
            raise ValueError("Every evidence record must be a dictionary.")

        article_representatives = self._one_passage_per_article(
            evidence_records
        )

        independent_records = self._remove_duplicate_reporting(
            article_representatives
        )

        result = self.base_aggregator.aggregate(independent_records)

        publisher_domains = set()
        unknown_publisher_count = 0

        for record in independent_records:
            domain = self._publisher_domain(record)

            if domain:
                publisher_domains.add(domain)
            else:
                unknown_publisher_count += 1

        domains = sorted(publisher_domains)
        independent_count = len(domains)

        requirement_met = (
            independent_count >= self.min_independent_sources
        )

        source_analysis = {
            "input_passages": len(evidence_records),
            "unique_articles": len(article_representatives),
            "independent_passage_groups": len(independent_records),
            "nonduplicate_passage_groups": len(independent_records),
            "unique_publisher_domains": independent_count,
            "publisher_domains": domains,
            "unknown_publisher_count": unknown_publisher_count,
            "minimum_independent_sources": self.min_independent_sources,
            "minimum_requirement_met": requirement_met,
            "publisher_attribution_policy": (
                "Archive hosts and unknown publisher domains are not "
                "counted as identifiable publishers."
            ),
            "limitation": (
                "Distinct publisher domains do not guarantee independent "
                "journalism. Text similarity cannot identify every "
                "syndicated or paraphrased report. Archived URLs do not "
                "establish the original publisher unless metadata is "
                "available."
            ),
        }

        result["source_analysis"] = source_analysis

        if (
            not requirement_met
            and result["verdict"] != "Insufficient Evidence"
        ):
            result["verdict"] = "Insufficient Evidence"
            result["decision_explanation"] = (
                "Insufficient Evidence: the available evidence does not "
                "meet the configured minimum identifiable-publisher "
                "requirement. Underlying NLI signals are retained for "
                "inspection."
            )

        return result
