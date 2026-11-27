
import pytest

from verification.verdict_aggregator import VerdictAggregator
from verification.source_aware_aggregator import SourceAwareVerdictAggregator


def make_evidence(
    evidence_id,
    domain,
    text,
    entailment=0.90,
    contradiction=0.03,
    neutral=0.07,
):
    return {
        "evidence_id": evidence_id,
        "article_id": evidence_id,
        "source_domain": domain,
        "source_url": f"https://{domain}/article/{evidence_id}",
        "evidence_text": text,
        "entailment": entailment,
        "contradiction": contradiction,
        "neutral": neutral,
    }


def make_aggregator(min_sources=2):
    return SourceAwareVerdictAggregator(
        base_aggregator=VerdictAggregator(),
        min_independent_sources=min_sources,
    )


def test_two_distinct_publishers_can_support_claim():
    records = [
        make_evidence(
            "article_1",
            "news-a.com",
            "The Earth revolves around the Sun according to astronomical observations.",
        ),
        make_evidence(
            "article_2",
            "news-b.com",
            "Astronomical observations confirm that Earth revolves around the Sun.",
        ),
    ]

    result = make_aggregator().aggregate(records)

    assert result["verdict"] == "Supported"
    assert result["source_analysis"]["unique_publisher_domains"] == 2
    assert result["source_analysis"]["minimum_requirement_met"] is True


def test_multiple_articles_from_same_publisher_count_as_one_source():
    records = [
        make_evidence(
            "article_1",
            "news-a.com",
            "The Earth revolves around the Sun according to astronomical observations.",
        ),
        make_evidence(
            "article_2",
            "news-a.com",
            "Astronomical observations confirm that Earth revolves around the Sun.",
        ),
    ]

    result = make_aggregator().aggregate(records)

    assert result["verdict"] == "Insufficient Evidence"
    assert result["source_analysis"]["unique_publisher_domains"] == 1


def test_exact_duplicate_passages_are_not_counted_twice():
    duplicate_text = (
        "The Earth revolves around the Sun according to astronomical observations."
    )

    records = [
        make_evidence("article_1", "news-a.com", duplicate_text),
        make_evidence("article_2", "news-b.com", duplicate_text),
    ]

    result = make_aggregator().aggregate(records)

    assert result["source_analysis"]["independent_passage_groups"] == 1
    assert result["source_analysis"]["unique_publisher_domains"] == 1
    assert result["verdict"] == "Insufficient Evidence"


def test_same_article_passages_are_reduced_to_one():
    records = [
        make_evidence(
            "same_article",
            "news-a.com",
            "The Earth revolves around the Sun according to astronomical observations.",
            entailment=0.90,
        ),
        make_evidence(
            "same_article",
            "news-a.com",
            "Astronomical observations confirm that Earth revolves around the Sun.",
            entailment=0.85,
        ),
    ]

    result = make_aggregator().aggregate(records)

    assert result["source_analysis"]["unique_articles"] == 1
    assert result["source_analysis"]["unique_publisher_domains"] == 1
    assert result["verdict"] == "Insufficient Evidence"


def test_two_sources_with_conflicting_evidence_remain_insufficient():
    records = [
        make_evidence(
            "article_1",
            "news-a.com",
            "The Earth revolves around the Sun according to astronomical observations.",
            entailment=0.90,
            contradiction=0.03,
            neutral=0.07,
        ),
        make_evidence(
            "article_2",
            "news-b.com",
            "The Earth does not revolve around the Sun according to this report.",
            entailment=0.03,
            contradiction=0.90,
            neutral=0.07,
        ),
    ]

    result = make_aggregator().aggregate(records)

    assert result["verdict"] == "Insufficient Evidence"


def test_empty_evidence_returns_insufficient():
    result = make_aggregator().aggregate([])

    assert result["verdict"] == "Insufficient Evidence"
    assert result["source_analysis"]["unique_publisher_domains"] == 0


def test_invalid_input_raises_error():
    aggregator = make_aggregator()

    with pytest.raises(ValueError):
        aggregator.aggregate("not a list")


def test_invalid_minimum_source_count_raises_error():
    with pytest.raises(ValueError):
        SourceAwareVerdictAggregator(
            VerdictAggregator(),
            min_independent_sources=0,
        )
