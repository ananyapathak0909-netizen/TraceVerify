
import pytest

from verification.pipeline import TraceVerifyPipeline


class MockRetriever:
    def retrieve(self, claim, top_k=20):
        return [
            {
                "evidence_id": "E1",
                "evidence_text": "The Earth revolves around the Sun.",
                "source_url": "https://example.com/1",
                "score": 0.90,
            }
        ]


class MockVerifier:
    def verify(self, claim, evidence_records):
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


class MockAggregator:
    def aggregate(self, evidence_records):
        return {
            "verdict": "Supported" if evidence_records else "Insufficient Evidence",
            "evidence_count": len(evidence_records),
            "decision_explanation": "Mock aggregation.",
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
    result = make_pipeline().analyze(
        "The Earth revolves around the Sun."
    )
    assert result["verdict"] == "Supported"
    assert result["evidence_count"] == 1
    assert result["relevant_evidence_count"] == 1


def test_pipeline_marks_reranking_skipped():
    result = make_pipeline().analyze(
        "The Earth revolves around the Sun."
    )
    assert result["reranking_status"] == "skipped"


def test_pipeline_counts_unique_sources():
    result = make_pipeline().analyze(
        "The Earth revolves around the Sun."
    )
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

    pipeline = make_pipeline(
        retriever=EmptyRetriever(),
        verifier=EmptyVerifier(),
    )

    result = pipeline.analyze("An unverified claim")

    assert result["verdict"] == "Insufficient Evidence"
    assert result["evidence_count"] == 0
    assert result["rejected_evidence_count"] == 0


def test_irrelevant_evidence_never_reaches_verifier():

    class MixedRetriever:
        def retrieve(self, claim, top_k=20):
            return [
                {
                    "evidence_id": "E1",
                    "evidence_text": (
                        "Nvidia CEO Jensen Huang leads the company."
                    ),
                    "source_url": "https://example.com/nvidia",
                    "score": 0.75,
                },
                {
                    "evidence_id": "E2",
                    "evidence_text": (
                        "Starbucks CEO Kevin Johnson announced a company update."
                    ),
                    "source_url": "https://example.com/starbucks",
                    "score": 0.41,
                },
            ]

    class RecordingVerifier:
        def __init__(self):
            self.received = None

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

    verifier = RecordingVerifier()

    pipeline = make_pipeline(
        retriever=MixedRetriever(),
        verifier=verifier,
    )

    result = pipeline.analyze(
        "Jensen Huang is the CEO of Nvidia"
    )

    assert len(verifier.received) == 1
    assert verifier.received[0]["evidence_id"] == "E1"
    assert result["relevant_evidence_count"] == 1
    assert result["rejected_evidence_count"] == 1
    assert result["rejected_evidence"][0]["evidence_id"] == "E2"


def test_all_irrelevant_evidence_produces_insufficient_evidence():

    class IrrelevantRetriever:
        def retrieve(self, claim, top_k=20):
            return [
                {
                    "evidence_id": "E1",
                    "evidence_text": (
                        "Starbucks CEO Kevin Johnson announced a company update."
                    ),
                    "source_url": "https://example.com/starbucks",
                    "score": 0.41,
                }
            ]

    class RecordingVerifier:
        def verify(self, claim, evidence_records):
            assert evidence_records == []
            return []

    pipeline = make_pipeline(
        retriever=IrrelevantRetriever(),
        verifier=RecordingVerifier(),
    )

    result = pipeline.analyze(
        "Jensen Huang is the CEO of Nvidia"
    )

    assert result["verdict"] == "Insufficient Evidence"
    assert result["evidence_count"] == 0
    assert result["rejected_evidence_count"] == 1
