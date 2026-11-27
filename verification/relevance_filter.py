
"""Conservative relevance filtering for retrieved evidence.

This transparent heuristic combines semantic similarity with meaningful
claim-term overlap. It is not a trained relevance classifier.
"""

import re
from typing import Dict, List, Tuple


class RelevanceFilter:
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been",
        "being", "has", "have", "had", "do", "does", "did", "of",
        "to", "in", "on", "at", "by", "for", "from", "with", "about",
        "and", "or", "but", "that", "this", "these", "those", "it",
        "its", "he", "she", "they", "them", "his", "her", "their",
        "as", "who", "which", "what", "when", "where", "why", "how",
        "according", "reportedly"
    }

    def __init__(
        self,
        min_similarity: float = 0.35,
        min_term_overlap: int = 2,
    ):
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        if min_term_overlap < 1:
            raise ValueError("min_term_overlap must be at least 1")

        self.min_similarity = min_similarity
        self.min_term_overlap = min_term_overlap

    @classmethod
    def _terms(cls, text: str) -> set:
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {
            word for word in words
            if len(word) > 2 and word not in cls.STOPWORDS
        }

    def assess(self, claim: str, evidence: Dict) -> Tuple[bool, str, int]:
        passage = str(evidence.get("evidence_text") or "").strip()

        if not passage:
            return False, "Empty evidence passage", 0

        try:
            similarity = float(evidence.get("score", 0.0))
        except (TypeError, ValueError):
            similarity = 0.0

        claim_terms = self._terms(claim)
        passage_terms = self._terms(passage)
        overlap = len(claim_terms.intersection(passage_terms))

        if similarity < self.min_similarity:
            return (
                False,
                f"Similarity {similarity:.3f} is below minimum "
                f"{self.min_similarity:.3f}",
                overlap,
            )

        if overlap < self.min_term_overlap:
            return (
                False,
                f"Only {overlap} meaningful claim terms overlap; "
                f"at least {self.min_term_overlap} are required",
                overlap,
            )

        return (
            True,
            f"Passed similarity and term-overlap checks "
            f"(similarity={similarity:.3f}, overlap={overlap})",
            overlap,
        )

    def filter(
        self, claim: str, evidence_records: List[Dict]
    ) -> Tuple[List[Dict], List[Dict]]:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a non-empty string")

        accepted = []
        rejected = []

        for original in evidence_records:
            record = dict(original)
            is_relevant, reason, overlap = self.assess(claim, record)

            record["relevance_status"] = (
                "accepted" if is_relevant else "rejected"
            )
            record["relevance_reason"] = reason
            record["relevance_term_overlap"] = overlap

            if is_relevant:
                accepted.append(record)
            else:
                rejected.append(record)

        return accepted, rejected

