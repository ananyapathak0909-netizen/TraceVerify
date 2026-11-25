
import pytest

from verification.pipeline import TraceVerifyPipeline


class MockRetriever:
    def retrieve(self, claim, top_k=20):
        return [
            {
                "evidence_id": "E1",
                "evidence_text": "The Earth revolves around the Sun.",
                "source_url": "https://example.com/1",
            }
        ]


class MockVerifier:
    def verify(self, claim, evidence_records):
        return [
            {
                **evidence_records[0],
                "nli_scores": {
                    "entailment": 0.95,
                    "contradiction": 0.02,
                    "neutral": 0.03,
                },
            }
        ]


class MockAggregator:
    
    def aggregate(self, evidence_records):
        return {
            "verdict": "Supported",
            "evidence_count": len(evidence_records),
            "decision_explanation": "Mock supporting evidence.",
            "supporting_evidence": evidence_records,
            "contradicting_evidence": [],
            "aggregation_scores": {
                "supporting_passages_count": len(evidence_records),
                "contradicting_passages_count": 0,
            },
            "thresholds_used": {},
        }


def make_pipeline(retriever=None, verifier=None, aggregator=None):
    return TraceVerifyPipeline(
        retriever=retriever or MockRetriever(),
        verifier=verifier or MockVerifier(),
        aggregator=aggregator or MockAggregator(),
    )


def test_pipeline_returns_verdict():
    result = make_pipeline().analyze("The Earth revolves around the Sun.")
    assert result["verdict"] == "Supported"
    assert result["evidence_count"] == 1


def test_pipeline_marks_reranking_skipped():
    result = make_pipeline().analyze("Test claim")
    assert result["reranking_status"] == "skipped"


def test_pipeline_counts_unique_sources():
    result = make_pipeline().analyze("Test claim")
    assert result["unique_source_count"] == 1


def test_pipeline_rejects_empty_claim():
    with pytest.raises(ValueError):
        make_pipeline().analyze("   ")


def test_pipeline_handles_no_retrieved_evidence():

    class EmptyRetriever:
        def retrieve(self, claim, top_k=20):
            return []

    class EmptyVerifier:
        def verify(self, claim, evidence_records):
            assert evidence_records == []
            return []

    class EmptyAggregator:
        def aggregate(self, evidence_records):
            return {
                "verdict": "Insufficient Evidence",
                "evidence_count": 0,
                "decision_explanation": "No evidence found.",
                "supporting_evidence": [],
                "contradicting_evidence": [],
                "aggregation_scores": {
                    "supporting_passages_count": 0,
                    "contradicting_passages_count": 0,
                },
                "thresholds_used": {},
            }

    pipeline = make_pipeline(
        retriever=EmptyRetriever(),
        verifier=EmptyVerifier(),
        aggregator=EmptyAggregator(),
    )

    result = pipeline.analyze("An unverified claim")
    assert result["verdict"] == "Insufficient Evidence"
    assert result["evidence_count"] == 0
