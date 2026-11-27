
"""
TraceVerify: End-to-end claim verification pipeline.

Pipeline:
1. Local evidence retrieval
2. Local relevance filtering
3. Optional live news retrieval
4. Optional evidence reranking
5. NLI verification
6. Verdict aggregation
7. Evidence-selection stability analysis
8. Claim-date temporal analysis

Important:
- Rejected evidence never influences the verdict.
- Live evidence is optional and disabled by default.
- Live evidence uses source-aware aggregation.
- Relevance filtering is a transparent heuristic.
- Verdict thresholds are provisional heuristics.
- Stability measures consistency, not factual correctness.
- Temporal analysis currently uses claim_date, not publication dates.
"""

from typing import Any, Dict, List, Optional

from retrieval.retriever import EvidenceRetriever
from retrieval.reranker import EvidenceReranker
from verification.nli_verifier import NLIVerifier
from verification.verdict_aggregator import VerdictAggregator
from verification.source_aware_aggregator import (
    SourceAwareVerdictAggregator,
)
from verification.stability_analyzer import StabilityAnalyzer
from verification.temporal_analyzer import TemporalAnalyzer
from verification.relevance_filter import RelevanceFilter


class TraceVerifyPipeline:
    """Connects all TraceVerify verification components."""

    def __init__(
        self,
        retriever: Optional[EvidenceRetriever] = None,
        verifier: Optional[NLIVerifier] = None,
        aggregator: Optional[Any] = None,
        reranker: Optional[EvidenceReranker] = None,
        enable_reranking: bool = False,
        stability_analyzer: Optional[StabilityAnalyzer] = None,
        temporal_analyzer: Optional[TemporalAnalyzer] = None,
        relevance_filter: Optional[RelevanceFilter] = None,
        live_evidence_processor: Optional[Any] = None,
        enable_live_evidence: bool = False,
        source_aware_aggregator: Optional[Any] = None,
    ):
        if not isinstance(enable_live_evidence, bool):
            raise ValueError("enable_live_evidence must be a boolean.")

        self.retriever = retriever or EvidenceRetriever()
        self.verifier = verifier or NLIVerifier()

        self.base_aggregator = (
            aggregator if aggregator is not None
            else VerdictAggregator(use_weighted_scores=False)
        )

        if not callable(getattr(self.base_aggregator, "aggregate", None)):
            raise ValueError("Aggregator must provide aggregate().")

        self.enable_live_evidence = enable_live_evidence
        self.live_evidence_processor = live_evidence_processor

        if self.enable_live_evidence:
            if self.live_evidence_processor is None:
                raise ValueError(
                    "Live evidence is enabled but no live evidence "
                    "processor was provided."
                )

            self.aggregator = (
                source_aware_aggregator
                if source_aware_aggregator is not None
                else SourceAwareVerdictAggregator(
                    base_aggregator=self.base_aggregator,
                    min_independent_sources=2,
                )
            )
        else:
            self.aggregator = self.base_aggregator

        if not callable(getattr(self.aggregator, "aggregate", None)):
            raise ValueError(
                "Source-aware aggregator must provide aggregate()."
            )

        self.enable_reranking = enable_reranking
        self.reranker = reranker

        if self.enable_reranking and self.reranker is None:
            self.reranker = EvidenceReranker()

        self.relevance_filter = relevance_filter or RelevanceFilter()

        self.stability_analyzer = (
            stability_analyzer
            if stability_analyzer is not None
            else StabilityAnalyzer(self.aggregator)
        )

        self.temporal_analyzer = (
            temporal_analyzer
            if temporal_analyzer is not None
            else TemporalAnalyzer()
        )

    @staticmethod
    def _validate_evidence_list(records: Any, component: str) -> List[Dict[str, Any]]:
        if not isinstance(records, list):
            raise TypeError(f"{component} must return a list of evidence records.")

        if not all(isinstance(record, dict) for record in records):
            raise TypeError(
                f"Every {component} evidence record must be a dictionary."
            )

        return records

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

        clean_claim = claim.strip()

        # 1. Retrieve local evidence.
        retrieved = self.retriever.retrieve(
            clean_claim,
            top_k=retrieval_top_k,
        )

        retrieved = self._validate_evidence_list(
            retrieved,
            "Local retriever",
        )

        # 2. Filter local evidence.
        local_relevant, local_rejected = self.relevance_filter.filter(
            clean_claim,
            retrieved,
        )

        # 3. Optionally retrieve live evidence.
        live_result = {
            "articles_found": 0,
            "articles_extracted": 0,
            "articles_failed": 0,
            "passages_generated": 0,
            "passages_accepted": 0,
            "passages_rejected": 0,
            "evidence": [],
            "rejected_evidence": [],
            "failed_articles": [],
        }

        live_evidence = []
        live_rejected = []

        if self.enable_live_evidence:
            live_result = self.live_evidence_processor.process(
                clean_claim
            )

            if not isinstance(live_result, dict):
                raise TypeError(
                    "Live evidence processor must return a dictionary."
                )

            live_evidence = self._validate_evidence_list(
                live_result.get("evidence", []),
                "Live evidence processor",
            )

            live_rejected = self._validate_evidence_list(
                live_result.get("rejected_evidence", []),
                "Live evidence processor rejected evidence",
            )

        # 4. Combine accepted local and live evidence.
        relevant = list(local_relevant) + list(live_evidence)

        # When combining sources, rank by retrieval relevance.
        if self.enable_live_evidence:
            relevant.sort(
                key=lambda record: float(record.get("score", 0.0) or 0.0),
                reverse=True,
            )

        rejected = list(local_rejected) + list(live_rejected)

        # 5. Optionally rerank accepted evidence.
        if self.enable_reranking:
            if self.reranker is None:
                raise RuntimeError("Reranking is enabled but unavailable.")

            selected = self.reranker.rerank(
                clean_claim,
                relevant,
                top_k=final_top_k,
                candidate_limit=len(relevant),
            )

            reranking_status = "enabled"
        else:
            selected = relevant[:final_top_k]
            reranking_status = "skipped"

        # 6. Run NLI only on accepted, selected evidence.
        verified = self.verifier.verify(
            clean_claim,
            selected,
        )

        verified = self._validate_evidence_list(
            verified,
            "NLI verifier",
        )

        # 7. Aggregate the verified evidence.
        aggregation = self.aggregator.aggregate(verified)

        # 8. Analyze stability with the same aggregation rules.
        if verified:
            stability_sizes = [
                size
                for size in [1, 3, 5, 10]
                if size <= len(verified)
            ]
        else:
            stability_sizes = [1]

        stability = self.stability_analyzer.analyze(
            verified,
            evidence_sizes=stability_sizes,
        )

        # 9. Analyze claim-date metadata.
        temporal = self.temporal_analyzer.analyze(verified)

        source_urls = {
            record.get("source_url")
            for record in verified
            if record.get("source_url")
        }

        publisher_domains = set()

        for record in verified:
            domain = (
                record.get("source_domain")
                or record.get("domain")
            )

            if domain:
                publisher_domains.add(str(domain).lower().removeprefix("www."))

        result = {
            "claim": clean_claim,
            "verdict": aggregation["verdict"],
            "decision_explanation": aggregation["decision_explanation"],

            # Backward-compatible local retrieval count.
            "retrieval_count": len(retrieved),

            # Combined evidence counts.
            "total_candidate_evidence_count": (
                len(retrieved)
                + live_result["passages_generated"]
            ),
            "relevant_evidence_count": len(relevant),
            "rejected_evidence_count": len(rejected),
            "evidence_count": aggregation.get(
                "evidence_count",
                len(verified),
            ),

            "unique_source_count": len(source_urls),
            "unique_publisher_count": len(publisher_domains),

            "reranking_status": reranking_status,
            "live_evidence_status": (
                "enabled" if self.enable_live_evidence else "disabled"
            ),

            "live_retrieval": {
                "articles_found": live_result["articles_found"],
                "articles_extracted": live_result["articles_extracted"],
                "articles_failed": live_result["articles_failed"],
                "passages_generated": live_result["passages_generated"],
                "passages_accepted": live_result["passages_accepted"],
                "passages_rejected": live_result["passages_rejected"],
                "failed_articles": live_result["failed_articles"],
            },

            "evidence": verified,
            "rejected_evidence": rejected,

            "supporting_evidence": aggregation.get(
                "supporting_evidence",
                [],
            ),
            "contradicting_evidence": aggregation.get(
                "contradicting_evidence",
                [],
            ),

            "aggregation_scores": aggregation.get(
                "aggregation_scores",
                {},
            ),
            "thresholds_used": aggregation.get(
                "thresholds_used",
                {},
            ),

            "source_analysis": aggregation.get(
                "source_analysis",
                None,
            ),

            "stability_analysis": stability,
            "temporal_analysis": temporal,
        }

        return result
