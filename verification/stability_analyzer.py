
"""
TraceVerify: Evidence Selection Stability Analyzer.

Measures whether a claim-level verdict changes when fewer evidence
passages are used.

A high stability score does NOT imply that a verdict is correct.
"""

from typing import Any, Callable, Dict, List


class StabilityAnalyzer:
    """Evaluates verdict consistency across different evidence-set sizes."""

    def __init__(self, aggregator):
        if not callable(getattr(aggregator, "aggregate", None)):
            raise ValueError("Aggregator must provide an aggregate() method.")

        self.aggregator = aggregator

    def analyze(
        self,
        evidence_records: List[Dict[str, Any]],
        evidence_sizes: List[int] = None,
    ) -> Dict[str, Any]:
        """
        Re-aggregate the same ranked evidence at different top-k sizes.

        Evidence records must already contain NLI scores.
        The input order is preserved; records are not re-ranked.
        """

        if not isinstance(evidence_records, list):
            raise ValueError("evidence_records must be a list.")

        if evidence_sizes is None:
            evidence_sizes = [1, 3, 5, 10]

        if not isinstance(evidence_sizes, list) or not evidence_sizes:
            raise ValueError("evidence_sizes must be a non-empty list.")

        for size in evidence_sizes:
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
            ):
                raise ValueError("Every evidence size must be a positive integer.")

        # Remove duplicate sizes while preserving their order.
        evidence_sizes = list(dict.fromkeys(evidence_sizes))

        results = []

        for size in evidence_sizes:
            selected = evidence_records[:size]
            aggregation = self.aggregator.aggregate(selected)

            results.append({
                "evidence_size": len(selected),
                "requested_size": size,
                "verdict": aggregation["verdict"],
                "decision_explanation": aggregation["decision_explanation"],
                "supporting_count": aggregation["aggregation_scores"][
                    "supporting_passages_count"
                ],
                "contradicting_count": aggregation["aggregation_scores"][
                    "contradicting_passages_count"
                ],
            })

        verdicts = [result["verdict"] for result in results]

        if not verdicts:
            stability_score = 0.0
            stable = False
        else:
            most_common_verdict_count = max(
                verdicts.count(verdict) for verdict in set(verdicts)
            )
            stability_score = most_common_verdict_count / len(verdicts)
            stable = len(set(verdicts)) == 1

        return {
            "stability_score": stability_score,
            "is_stable": stable,
            "unique_verdicts": list(dict.fromkeys(verdicts)),
            "runs": results,
            "interpretation": (
                "Verdict remained consistent across tested evidence sizes."
                if stable
                else "Verdict changed across tested evidence sizes; "
                     "the result is sensitive to evidence selection."
            ),
            "limitation": (
                "Stability measures consistency, not factual correctness. "
                "All runs use prefixes of the same ranked evidence list."
            ),
        }
