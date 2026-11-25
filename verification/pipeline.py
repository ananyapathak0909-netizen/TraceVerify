
"""
TraceVerify: End-to-end claim verification pipeline.

Pipeline:
1. Evidence retrieval
2. Optional evidence reranking
3. NLI verification
4. Verdict aggregation
5. Evidence-selection stability analysis
6. Claim-date temporal analysis

Important:
- Reranking is disabled by default.
- Verdict thresholds are provisional heuristics.
- Stability measures consistency, not factual correctness.
- Temporal analysis uses claim_date, not publication dates.
"""

from typing import Any, Dict, List, Optional

from retrieval.retriever import EvidenceRetriever
from retrieval.reranker import EvidenceReranker
from verification.nli_verifier import NLIVerifier
from verification.verdict_aggregator import VerdictAggregator
from verification.stability_analyzer import StabilityAnalyzer
from verification.temporal_analyzer import TemporalAnalyzer


class TraceVerifyPipeline:
    """Connects all TraceVerify verification components."""

    def __init__(
        self,
        retriever: Optional[EvidenceRetriever] = None,
        verifier: Optional[NLIVerifier] = None,
        aggregator: Optional[VerdictAggregator] = None,
        reranker: Optional[EvidenceReranker] = None,
        enable_reranking: bool = False,
        stability_analyzer: Optional[StabilityAnalyzer] = None,
        temporal_analyzer: Optional[TemporalAnalyzer] = None,
    ):
        self.retriever = retriever or EvidenceRetriever()
        self.verifier = verifier or NLIVerifier()
        self.aggregator = aggregator or VerdictAggregator(
            use_weighted_scores=False
        )

        self.enable_reranking = enable_reranking
        self.reranker = reranker

        if self.enable_reranking and self.reranker is None:
            self.reranker = EvidenceReranker()

        self.stability_analyzer = (
            stability_analyzer or StabilityAnalyzer(self.aggregator)
        )
        self.temporal_analyzer = temporal_analyzer or TemporalAnalyzer()

    def analyze(
        self,
        claim: str,
        retrieval_top_k: int = 20,
        final_top_k: int = 5,
    ) -> Dict[str, Any]:

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a non-empty string.")

        if (
            isinstance(retrieval_top_k, bool)
            or not isinstance(retrieval_top_k, int)
            or retrieval_top_k <= 0
        ):
            raise ValueError("retrieval_top_k must be a positive integer.")

        if (
            isinstance(final_top_k, bool)
            or not isinstance(final_top_k, int)
            or final_top_k <= 0
        ):
            raise ValueError("final_top_k must be a positive integer.")

        # 1. Retrieve evidence.
        retrieved = self.retriever.retrieve(
            claim,
            top_k=retrieval_top_k,
        )

        if not isinstance(retrieved, list):
            raise TypeError("Retriever must return a list of evidence records.")

        # 2. Optionally rerank evidence.
        if self.enable_reranking:
            if self.reranker is None:
                raise RuntimeError("Reranking is enabled but unavailable.")

            selected = self.reranker.rerank(
                claim,
                retrieved,
                top_k=final_top_k,
                candidate_limit=retrieval_top_k,
            )
            reranking_status = "enabled"
        else:
            selected = retrieved[:final_top_k]
            reranking_status = "skipped"

        # 3. Run NLI verification.
        verified = self.verifier.verify(claim, selected)

        if not isinstance(verified, list):
            raise TypeError("NLI verifier must return a list.")

        # 4. Aggregate the final verdict.
        aggregation = self.aggregator.aggregate(verified)

        # 5. Analyze stability across meaningful evidence-set sizes.
        if verified:
            stability_sizes = [
                size for size in [1, 3, 5, 10]
                if size <= len(verified)
            ]
        else:
            stability_sizes = [1]

        stability = self.stability_analyzer.analyze(
            verified,
            evidence_sizes=stability_sizes,
        )

        # 6. Analyze claim-date metadata.
        temporal = self.temporal_analyzer.analyze(verified)

        # Count unique evidence sources.
        source_urls = {
            record.get("source_url")
            for record in verified
            if record.get("source_url")
        }

        return {
            "claim": claim.strip(),
            "verdict": aggregation["verdict"],
            "decision_explanation": aggregation["decision_explanation"],
            "retrieval_count": len(retrieved),
            "evidence_count": aggregation["evidence_count"],
            "unique_source_count": len(source_urls),
            "reranking_status": reranking_status,
            "evidence": verified,
            "supporting_evidence": aggregation["supporting_evidence"],
            "contradicting_evidence": aggregation["contradicting_evidence"],
            "aggregation_scores": aggregation["aggregation_scores"],
            "thresholds_used": aggregation["thresholds_used"],
            "stability_analysis": stability,
            "temporal_analysis": temporal,
        }
