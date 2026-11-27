
from verification.pipeline import TraceVerifyPipeline
from verification.verdict_aggregator import VerdictAggregator


class MockRetriever:
    def retrieve(self, claim, top_k=20):
        return [{
            "evidence_id": "LOCAL1",
            "evidence_text": "Earth revolves around the Sun.",
            "source_url": "https://local-news.com/earth",
            "source_domain": "local-news.com",
            "score": 0.90,
        }]


class MockLiveProcessor:
    def __init__(self, evidence=None):
        self.evidence = evidence or []
        self.called = False

    def process(self, claim):
        self.called = True
        return {
            "articles_found": len(self.evidence),
            "articles_extracted": len(self.evidence),
            "articles_failed": 0,
            "passages_generated": len(self.evidence),
            "passages_accepted": len(self.evidence),
            "passages_rejected": 0,
            "evidence": self.evidence,
            "rejected_evidence": [],
            "failed_articles": [],
        }


class MockVerifier:
    def __init__(self):
        self.received = []

    def verify(self, claim, evidence_records):
        self.received = evidence_records

        return [
            {
                **record,
                "nli_scores": {
                    "entailment": 0.95,
                    "contradiction": 0.02,
                    "neutral": 0.03,
                },
            }
            for record in evidence_records
        ]


class PassThroughFilter:
    def filter(self, claim, records):
        return records, []


class MockAggregator:
    def aggregate(self, records):
        return {
            "verdict": "Supported" if records else "Insufficient Evidence",
            "evidence_count": len(records),
            "decision_explanation": "Mock aggregation.",
            "supporting_evidence": records,
            "contradicting_evidence": [],
            "aggregation_scores": {
                "supporting_passages_count": len(records),
                "contradicting_passages_count": 0,
            },
            "thresholds_used": {},
        }


def make_live_evidence(
    article_id,
    domain,
    text="Earth revolves around the Sun.",
):
    return {
        "article_id": article_id,
        "evidence_id": article_id,
        "evidence_text": text,
        "source_domain": domain,
        "source_url": f"https://{domain}/{article_id}",
        "source_type": "live_news",
        "score": 0.90,
    }


def make_pipeline(live_processor, verifier=None):
    return TraceVerifyPipeline(
        retriever=MockRetriever(),
        verifier=verifier or MockVerifier(),
        aggregator=MockAggregator(),
        relevance_filter=PassThroughFilter(),
        live_evidence_processor=live_processor,
        enable_live_evidence=True,
    )


def test_live_evidence_is_retrieved_and_combined():
    live = MockLiveProcessor([
        make_live_evidence("LIVE1", "live-news.com"),
    ])

    verifier = MockVerifier()
    result = make_pipeline(live, verifier).analyze(
        "Earth revolves around the Sun."
    )

    assert live.called is True
    assert len(verifier.received) == 2
    assert result["live_evidence_status"] == "enabled"
    assert result["relevant_evidence_count"] == 2


def test_live_disabled_does_not_fetch_live_evidence():
    live = MockLiveProcessor([
        make_live_evidence("LIVE1", "live-news.com"),
    ])

    pipeline = TraceVerifyPipeline(
        retriever=MockRetriever(),
        verifier=MockVerifier(),
        aggregator=MockAggregator(),
        relevance_filter=PassThroughFilter(),
        live_evidence_processor=live,
        enable_live_evidence=False,
    )

    result = pipeline.analyze("Earth revolves around the Sun.")

    assert live.called is False
    assert result["live_evidence_status"] == "disabled"
    assert result["evidence_count"] == 1


def test_source_aware_mode_requires_two_publishers():
    live = MockLiveProcessor([])

    pipeline = make_pipeline(live)

    result = pipeline.analyze("Earth revolves around the Sun.")

    assert result["verdict"] == "Insufficient Evidence"
    assert result["source_analysis"]["unique_publisher_domains"] == 1
    assert result["source_analysis"]["minimum_requirement_met"] is False


def test_duplicate_passages_do_not_count_as_two_publishers():
    duplicate_text = "Earth revolves around the Sun."

    live = MockLiveProcessor([
        make_live_evidence(
            "LIVE1",
            "live-news.com",
            duplicate_text,
        ),
    ])

    pipeline = make_pipeline(live)

    result = pipeline.analyze("Earth revolves around the Sun.")

    # Local and live evidence have identical text.
    assert result["source_analysis"]["independent_passage_groups"] == 1
    assert result["source_analysis"]["unique_publisher_domains"] == 1
    assert result["verdict"] == "Insufficient Evidence"
