"""
TraceVerify: Verdict Aggregation Engine.

This module provides the VerdictAggregator class for synthesizing NLI scores
from multiple evidence passages into a preliminary claim-level verdict:
  - Supported
  - Refuted
  - Insufficient Evidence

IMPORTANT METHODOLOGICAL NOTE:
The default thresholds and decision boundaries in this module are provisional
heuristic parameters for research experimentation. They are NOT scientifically
calibrated constants. Thresholds should be tuned or calibrated against annotated
validation sets (e.g. AVeriTeC development set) for specific domains.
"""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

from config import (
    VERDICT_INSUFFICIENT,
    VERDICT_REFUTED,
    VERDICT_SUPPORTED,
    VALID_VERDICTS,
)

logger = logging.getLogger(__name__)

# Default provisional heuristic parameters
DEFAULT_ENTAILMENT_THRESHOLD = 0.50
DEFAULT_CONTRADICTION_THRESHOLD = 0.50
DEFAULT_CONFLICT_TOLERANCE = 0.15


class VerdictAggregator:
    """
    Transparent, deterministic rule-based verdict aggregator that synthesizes
    passage-level Natural Language Inference (NLI) signals into a preliminary verdict.

    Adheres strictly to the three-way verdict space:
      - Supported: Evidence sufficiently and predominantly entails the claim.
      - Refuted: Evidence sufficiently and predominantly contradicts the claim.
      - Insufficient Evidence: Evidence is neutral, missing, weak, or irreconcilably conflicting.

    WEIGHTING STRATEGY NOTE:
    By default, `use_weighted_scores=False`, using simple, deterministic arithmetic
    means across evidence passages. When `use_weighted_scores=True`, raw passage
    relevance scores (such as Cross-Encoder logits, which can be negative or unbounded)
    are transformed using numerically stable softmax into a valid convex probability
    distribution (summing to 1.0), preventing negative or arbitrary weights from
    corrupting aggregation.
    """

    def __init__(
        self,
        entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        conflict_tolerance: float = DEFAULT_CONFLICT_TOLERANCE,
        use_weighted_scores: bool = False,
        temperature: float = 1.0,
    ):
        """
        Initializes the VerdictAggregator with configurable thresholds.

        Args:
            entailment_threshold: Minimum passage-level entailment score to consider
                                  an evidence passage as actively supporting (provisional heuristic).
            contradiction_threshold: Minimum passage-level contradiction score to consider
                                     an evidence passage as actively contradicting (provisional heuristic).
            conflict_tolerance: Maximum allowable margin between support and contradiction
                                signals before classifying the state as conflicting evidence.
            use_weighted_scores: Whether to incorporate passage relevance weights.
                                 If False (default), simple arithmetic means are used.
                                 If True, stable softmax weighting is applied to raw relevance scores.
            temperature: Positive scaling parameter for softmax weighting (default: 1.0).
        """
        self._validate_parameters(
            entailment_threshold,
            contradiction_threshold,
            conflict_tolerance,
            temperature,
        )

        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.conflict_tolerance = conflict_tolerance
        self.use_weighted_scores = use_weighted_scores
        self.temperature = float(temperature)

    @staticmethod
    def _validate_parameters(
        entailment_thresh: float,
        contradiction_thresh: float,
        conflict_tol: float,
        temperature: float,
    ) -> None:
        """Validates that all heuristic thresholds and temperature are within valid numerical bounds."""
        for name, val in [
            ("entailment_threshold", entailment_thresh),
            ("contradiction_threshold", contradiction_thresh),
            ("conflict_tolerance", conflict_tol),
        ]:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a numeric value, got {type(val).__name__}.")
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}.")

        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError(f"temperature must be a numeric value, got {type(temperature).__name__}.")
        if temperature <= 0 or math.isnan(temperature) or math.isinf(temperature):
            raise ValueError(f"temperature must be a positive finite number, got {temperature}.")

    @staticmethod
    def _compute_softmax_weights(raw_scores: List[float], temperature: float = 1.0) -> List[float]:
        """
        Transforms raw, potentially unbounded or negative relevance scores
        (e.g. Cross-Encoder logits) into a valid probability distribution
        using numerically stable softmax:
            w_i = exp((s_i - max(s)) / T) / sum(exp((s_j - max(s)) / T))

        Guarantees that weights are strictly positive and sum to 1.0 without overflow.
        """
        if not raw_scores:
            return []
        if len(raw_scores) == 1:
            return [1.0]

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature <= 0
            or math.isnan(temperature)
            or math.isinf(temperature)
        ):
            raise ValueError(f"Softmax temperature must be a positive finite number, got {temperature}.")

        max_s = max(raw_scores)
        temp = float(temperature)
        exp_scores = [math.exp((s - max_s) / temperature) for s in raw_scores]
        sum_exp = sum(exp_scores)

        if sum_exp <= 0 or math.isinf(sum_exp) or math.isnan(sum_exp):
            return [1.0 / len(raw_scores)] * len(raw_scores)

        return [s / sum_exp for s in exp_scores]

    @staticmethod
    def _extract_nli_scores(record: Dict[str, Any], index: int) -> Tuple[float, float, float]:
        """
        Extracts and validates entailment, contradiction, and neutral scores
        from an evidence record dictionary.

        Supports standard keys:
          - entailment / entailment_score
          - contradiction / contradiction_score
          - neutral / neutral_score
        """
        # Entailment
        entailment = record.get("entailment")
        if entailment is None:
            entailment = record.get("entailment_score")

        # Contradiction
        contradiction = record.get("contradiction")
        if contradiction is None:
            contradiction = record.get("contradiction_score")

        # Neutral
        neutral = record.get("neutral")
        if neutral is None:
            neutral = record.get("neutral_score")

        # Check for nested nli_scores dict
        if entailment is None or contradiction is None or neutral is None:
            nested = record.get("nli_scores", {})
            if isinstance(nested, dict):
                entailment = entailment if entailment is not None else nested.get("entailment", nested.get("entailment_score"))
                contradiction = contradiction if contradiction is not None else nested.get("contradiction", nested.get("contradiction_score"))
                neutral = neutral if neutral is not None else nested.get("neutral", nested.get("neutral_score"))

        if entailment is None or contradiction is None or neutral is None:
            missing = []
            if entailment is None:
                missing.append("entailment")
            if contradiction is None:
                missing.append("contradiction")
            if neutral is None:
                missing.append("neutral")
            raise ValueError(
                f"Evidence record at index {index} is missing required NLI score field(s): {missing}."
            )

        # Validate numeric types and ranges
        for score_name, score_val in [
            ("entailment", entailment),
            ("contradiction", contradiction),
            ("neutral", neutral),
        ]:
            if not isinstance(score_val, (int, float)):
                raise ValueError(
                    f"Evidence record at index {index} has non-numeric {score_name} score: {score_val} ({type(score_val).__name__})."
                )
            if not (0.0 <= float(score_val) <= 1.0):
                raise ValueError(
                    f"Evidence record at index {index} has {score_name} score out of [0, 1] range: {score_val}."
                )

        return float(entailment), float(contradiction), float(neutral)

    def aggregate(
        self,
        evidence_records: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Aggregates NLI scores from multiple evidence records to produce a deterministic verdict.

        Args:
            evidence_records: List of dictionaries, each containing NLI scores for
                              entailment, contradiction, and neutral.

        Returns:
            A structured dictionary containing:
              - verdict: 'Supported', 'Refuted', or 'Insufficient Evidence'
              - evidence_count: Total number of evaluated passages
              - aggregation_scores: Summary metrics (means, maximums, counts)
              - supporting_evidence: Passages meeting the support threshold
              - supporting_evidence_summary: Alias for supporting_evidence
              - contradicting_evidence: Passages meeting the contradiction threshold
              - contradicting_evidence_summary: Alias for contradicting_evidence
              - decision_explanation: Human-readable rationale for the verdict
              - thresholds_used: Threshold parameters used for the decision
        """
        # Validate container
        if not isinstance(evidence_records, list):
            raise ValueError(
                f"Evidence records must be a list of dictionaries, got {type(evidence_records).__name__}."
            )

        # Handle empty evidence list safely (Case 0)
        if not evidence_records:
            return self._build_empty_result()

        # Validate and extract scores for each record
        parsed_records: List[Dict[str, Any]] = []
        for idx, item in enumerate(evidence_records):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Evidence record at index {idx} must be a dictionary, got {type(item).__name__}."
                )

            entail, contra, neut = self._extract_nli_scores(item, idx)

            parsed_records.append({
                "record": item,
                "entailment": entail,
                "contradiction": contra,
                "neutral": neut,
            })

        count = len(parsed_records)
        entail_scores = [p["entailment"] for p in parsed_records]
        contra_scores = [p["contradiction"] for p in parsed_records]
        neut_scores = [p["neutral"] for p in parsed_records]

        # 1. Summary unweighted metrics (always calculated and reported)
        mean_entail = sum(entail_scores) / count
        mean_contra = sum(contra_scores) / count
        mean_neut = sum(neut_scores) / count

        max_entail = max(entail_scores)
        max_contra = max(contra_scores)
        max_neut = max(neut_scores)

        # 2. Decision effective scores: cleanly separated between unweighted and weighted paths
        if self.use_weighted_scores:
            # Weighted path: transform raw relevance scores (e.g. Cross-Encoder logits) via stable softmax
            raw_weights: List[float] = []
            for p in parsed_records:
                w = p["record"].get("reranker_score", p["record"].get("score", 0.0))
                if not isinstance(w, (int, float)) or math.isnan(w) or math.isinf(w):
                    w = 0.0
                raw_weights.append(float(w))

            normalized_weights = self._compute_softmax_weights(raw_weights, temperature=self.temperature)
            eff_entail = sum(e * w for e, w in zip(entail_scores, normalized_weights))
            eff_contra = sum(c * w for c, w in zip(contra_scores, normalized_weights))
            eff_neut = sum(n * w for n, w in zip(neut_scores, normalized_weights))
        else:
            # Unweighted path (default): simple arithmetic mean
            eff_entail = mean_entail
            eff_contra = mean_contra
            eff_neut = mean_neut

        # Identify passage-level supporting and contradicting evidence summaries
        supporting_passages: List[Dict[str, Any]] = []
        contradicting_passages: List[Dict[str, Any]] = []

        for p in parsed_records:
            rec = p["record"]
            ev_id = rec.get("evidence_id", "unknown")
            text = str(rec.get("evidence_text", ""))
            url = str(rec.get("source_url", ""))

            # Mutually exclusive passage classification:
            # 1. Supporting: entailment >= threshold AND entailment > contradiction AND entailment > neutral
            if (
                p["entailment"] >= self.entailment_threshold
                and p["entailment"] > p["contradiction"]
                and p["entailment"] > p["neutral"]
            ):
                supporting_passages.append({
                    "evidence_id": ev_id,
                    "entailment_score": p["entailment"],
                    "contradiction_score": p["contradiction"],
                    "neutral_score": p["neutral"],
                    "evidence_text": text,
                    "source_url": url,
                })
            # 2. Contradicting: contradiction >= threshold AND contradiction > entailment AND contradiction > neutral
            elif (
                p["contradiction"] >= self.contradiction_threshold
                and p["contradiction"] > p["entailment"]
                and p["contradiction"] > p["neutral"]
            ):
                contradicting_passages.append({
                    "evidence_id": ev_id,
                    "contradiction_score": p["contradiction"],
                    "entailment_score": p["entailment"],
                    "neutral_score": p["neutral"],
                    "evidence_text": text,
                    "source_url": url,
                })
            # Otherwise: neutral / unclear (neither active support nor active contradiction)

        num_supporting = len(supporting_passages)
        num_contradicting = len(contradicting_passages)

        # ---------------------------------------------------------------------
        # DETERMINISTIC DECISION LOGIC
        # ---------------------------------------------------------------------

        # Rule 1: Neutral evidence alone cannot establish Support or Refute
        has_active_support = (num_supporting > 0) and (max_entail >= self.entailment_threshold)
        has_active_contradiction = (num_contradicting > 0) and (max_contra >= self.contradiction_threshold)

        if not has_active_support and not has_active_contradiction:
            verdict = VERDICT_INSUFFICIENT
            explanation = (
                f"Insufficient evidence: All {count} passage(s) are predominantly neutral. "
                "Neutral evidence alone cannot establish Support or Refute."
            )

        # Rule 2: Conflicting evidence detection
        elif has_active_support and has_active_contradiction:
            margin = abs(eff_entail - eff_contra)
            if margin <= self.conflict_tolerance:
                verdict = VERDICT_INSUFFICIENT
                explanation = (
                    f"Insufficient evidence (Conflicting Evidence): Identified {num_supporting} supporting "
                    f"passage(s) (max entailment: {max_entail:.4f}) and {num_contradicting} contradicting "
                    f"passage(s) (max contradiction: {max_contra:.4f}). The signal margin ({margin:.4f}) "
                    f"is within conflict tolerance ({self.conflict_tolerance:.4f}), indicating irreconcilable conflict."
                )
            elif eff_entail > eff_contra:
                verdict = VERDICT_SUPPORTED
                explanation = (
                    f"Supported: Supporting evidence ({num_supporting} passage(s), eff score: {eff_entail:.4f}) "
                    f"predominates over contradicting evidence ({num_contradicting} passage(s), eff score: {eff_contra:.4f}) "
                    f"by a margin of {margin:.4f}."
                )
            else:
                verdict = VERDICT_REFUTED
                explanation = (
                    f"Refuted: Contradicting evidence ({num_contradicting} passage(s), eff score: {eff_contra:.4f}) "
                    f"predominates over supporting evidence ({num_supporting} passage(s), eff score: {eff_entail:.4f}) "
                    f"by a margin of {margin:.4f}."
                )

        # Rule 3: Clear Support (Active support without active contradiction)
        elif has_active_support and not has_active_contradiction:
            verdict = VERDICT_SUPPORTED
            explanation = (
                f"Supported: Found {num_supporting} supporting passage(s) meeting entailment threshold "
                f"(threshold: {self.entailment_threshold:.2f}, max entailment: {max_entail:.4f}, mean entailment: {mean_entail:.4f}) "
                "with no active contradiction."
            )

        # Rule 4: Clear Refutation (Active contradiction without active support)
        else:
            verdict = VERDICT_REFUTED
            explanation = (
                f"Refuted: Found {num_contradicting} contradicting passage(s) meeting contradiction threshold "
                f"(threshold: {self.contradiction_threshold:.2f}, max contradiction: {max_contra:.4f}, mean contradiction: {mean_contra:.4f}) "
                "with no active support."
            )

        # Assemble aggregation scores summary
        aggregation_scores = {
            "mean_entailment": float(mean_entail),
            "mean_contradiction": float(mean_contra),
            "mean_neutral": float(mean_neut),
            "max_entailment": float(max_entail),
            "max_contradiction": float(max_contra),
            "max_neutral": float(max_neut),
            "effective_entailment": float(eff_entail),
            "effective_contradiction": float(eff_contra),
            "effective_neutral": float(eff_neut),
            "supporting_passages_count": num_supporting,
            "contradicting_passages_count": num_contradicting,
            "neutral_passages_count": count - (num_supporting + num_contradicting),
        }

        thresholds_metadata = {
            "entailment_threshold": self.entailment_threshold,
            "contradiction_threshold": self.contradiction_threshold,
            "conflict_tolerance": self.conflict_tolerance,
            "use_weighted_scores": self.use_weighted_scores,
            "temperature": self.temperature,
            "note": "Provisional heuristic parameters; not scientifically calibrated.",
        }

        return {
            "verdict": verdict,
            "evidence_count": count,
            "aggregation_scores": aggregation_scores,
            "supporting_evidence": supporting_passages,
            "supporting_evidence_summary": supporting_passages,
            "contradicting_evidence": contradicting_passages,
            "contradicting_evidence_summary": contradicting_passages,
            "decision_explanation": explanation,
            "thresholds_used": thresholds_metadata,
        }

    def _build_empty_result(self) -> Dict[str, Any]:
        """Returns safe default structure when zero evidence records are provided."""
        return {
            "verdict": VERDICT_INSUFFICIENT,
            "evidence_count": 0,
            "aggregation_scores": {
                "mean_entailment": 0.0,
                "mean_contradiction": 0.0,
                "mean_neutral": 0.0,
                "max_entailment": 0.0,
                "max_contradiction": 0.0,
                "max_neutral": 0.0,
                "effective_entailment": 0.0,
                "effective_contradiction": 0.0,
                "effective_neutral": 0.0,
                "supporting_passages_count": 0,
                "contradicting_passages_count": 0,
                "neutral_passages_count": 0,
            },
            "supporting_evidence": [],
            "supporting_evidence_summary": [],
            "contradicting_evidence": [],
            "contradicting_evidence_summary": [],
            "decision_explanation": "Insufficient evidence: No evidence records were provided.",
            "thresholds_used": {
                "entailment_threshold": self.entailment_threshold,
                "contradiction_threshold": self.contradiction_threshold,
                "conflict_tolerance": self.conflict_tolerance,
                "use_weighted_scores": self.use_weighted_scores,
                "temperature": self.temperature,
                "note": "Provisional heuristic parameters; not scientifically calibrated.",
            },
        }
