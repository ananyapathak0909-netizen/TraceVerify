"""
Unit and Integration Test Suite: Verdict Aggregation Engine.

Verifies:
  1. Clear 'Supported' verdict when entailment evidence dominates
  2. Clear 'Refuted' verdict when contradiction evidence dominates
  3. Neutral evidence alone NEVER establishes Support or Refute
  4. Conflicting evidence resolution to 'Insufficient Evidence'
  5. Decisive support margin in mixed evidence
  6. Empty evidence handling (returns 'Insufficient Evidence')
  7. Strict determinism (identical results across repeated runs)
  8. Configurable threshold behavior (entailment and contradiction)
  9. Default unweighted behavior (simple arithmetic mean)
  10. Softmax weighting with negative and unbounded Cross-Encoder logits
  11. Invalid input: container not a list
  12. Invalid input: element not a dict
  13. Invalid input: missing NLI scores
  14. Invalid input: score out of range
  15. Invalid input: non-numeric score
  16. Invalid threshold initialization
  17. Neutral-dominant evidence not classified as supporting or refuting
  18. Invalid temperature parameter validation
  19. Output dictionary schema completeness and documentation metadata
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from verification import VerdictAggregator
from config import (
    VALID_VERDICTS,
    VERDICT_INSUFFICIENT,
    VERDICT_REFUTED,
    VERDICT_SUPPORTED,
)


# =============================================================================
# TEST FIXTURES
# =============================================================================

def make_evidence(
    ev_id: str,
    entail: float,
    contra: float,
    neut: float,
    text: str = "Sample evidence passage text.",
    url: str = "https://example.com/source",
    score: float = 0.85,
    reranker_score: float = 0.0,
) -> Dict[str, Any]:
    """Helper to construct standard evidence dictionary."""
    return {
        "evidence_id": ev_id,
        "entailment": entail,
        "contradiction": contra,
        "neutral": neut,
        "evidence_text": text,
        "source_url": url,
        "score": score,
        "reranker_score": reranker_score,
    }


# =============================================================================
# INDEPENDENT TEST FUNCTIONS
# =============================================================================

def test_clear_supported_verdict():
    aggregator = VerdictAggregator()
    records = [
        make_evidence("ev_1", entail=0.92, contra=0.03, neut=0.05),
        make_evidence("ev_2", entail=0.88, contra=0.04, neut=0.08),
        make_evidence("ev_3", entail=0.10, contra=0.05, neut=0.85),
    ]

    result = aggregator.aggregate(records)

    assert result["verdict"] == VERDICT_SUPPORTED
    assert result["evidence_count"] == 3
    assert len(result["supporting_evidence"]) == 2
    assert len(result["contradicting_evidence"]) == 0
    assert result["aggregation_scores"]["supporting_passages_count"] == 2
    assert result["aggregation_scores"]["contradicting_passages_count"] == 0
    assert "Supported" in result["decision_explanation"]


def test_clear_refuted_verdict():
    aggregator = VerdictAggregator()
    records = [
        make_evidence("ev_1", entail=0.02, contra=0.95, neut=0.03),
        make_evidence("ev_2", entail=0.05, contra=0.89, neut=0.06),
        make_evidence("ev_3", entail=0.08, contra=0.12, neut=0.80),
    ]

    result = aggregator.aggregate(records)

    assert result["verdict"] == VERDICT_REFUTED
    assert result["evidence_count"] == 3
    assert len(result["contradicting_evidence"]) == 2
    assert len(result["supporting_evidence"]) == 0
    assert result["aggregation_scores"]["contradicting_passages_count"] == 2
    assert result["aggregation_scores"]["supporting_passages_count"] == 0
    assert "Refuted" in result["decision_explanation"]


def test_neutral_evidence_alone_cannot_establish_support_or_refute():
    """
    Neutral evidence alone cannot establish Support or Refute.
    Even with high neutral confidence, verdict must be Insufficient Evidence.
    """
    aggregator = VerdictAggregator()
    records = [
        make_evidence("ev_1", entail=0.05, contra=0.05, neut=0.90),
        make_evidence("ev_2", entail=0.10, contra=0.08, neut=0.82),
        make_evidence("ev_3", entail=0.02, contra=0.03, neut=0.95),
    ]

    result = aggregator.aggregate(records)

    assert result["verdict"] == VERDICT_INSUFFICIENT
    assert len(result["supporting_evidence"]) == 0
    assert len(result["contradicting_evidence"]) == 0
    assert "neutral" in result["decision_explanation"].lower()
    assert "cannot establish support or refute" in result["decision_explanation"].lower()


def test_conflicting_evidence_resolves_to_insufficient_evidence():
    """
    When strong entailment and strong contradiction are both present
    within conflict tolerance, verdict must be Insufficient Evidence.
    """
    aggregator = VerdictAggregator(conflict_tolerance=0.15)
    records = [
        make_evidence("ev_sup", entail=0.91, contra=0.04, neut=0.05),
        make_evidence("ev_ref", entail=0.03, contra=0.89, neut=0.08),
    ]

    result = aggregator.aggregate(records)

    assert result["verdict"] == VERDICT_INSUFFICIENT
    assert len(result["supporting_evidence"]) == 1
    assert len(result["contradicting_evidence"]) == 1
    assert "Conflicting Evidence" in result["decision_explanation"]


def test_decisive_support_margin_in_mixed_evidence():
    """
    When supporting evidence decisively predominates over minor contradiction
    beyond conflict tolerance, verdict establishes Support.
    """
    aggregator = VerdictAggregator(conflict_tolerance=0.15)
    records = [
        make_evidence("ev_1", entail=0.95, contra=0.02, neut=0.03),
        make_evidence("ev_2", entail=0.90, contra=0.05, neut=0.05),
        make_evidence("ev_3", entail=0.10, contra=0.55, neut=0.35),
    ]

    result = aggregator.aggregate(records)

    assert result["verdict"] == VERDICT_SUPPORTED
    assert len(result["supporting_evidence"]) == 2
    assert len(result["contradicting_evidence"]) == 1
    assert "predominates" in result["decision_explanation"].lower()


def test_empty_evidence_list_returns_insufficient_evidence():
    aggregator = VerdictAggregator()
    result = aggregator.aggregate([])

    assert result["verdict"] == VERDICT_INSUFFICIENT
    assert result["evidence_count"] == 0
    assert result["supporting_evidence"] == []
    assert result["contradicting_evidence"] == []
    assert result["aggregation_scores"]["mean_entailment"] == 0.0
    assert "No evidence records were provided" in result["decision_explanation"]


def test_deterministic_results():
    """Verifies that the same input produces identical output across multiple runs."""
    aggregator = VerdictAggregator()
    records = [
        make_evidence("ev_1", entail=0.75, contra=0.15, neut=0.10),
        make_evidence("ev_2", entail=0.65, contra=0.20, neut=0.15),
    ]

    run1 = aggregator.aggregate(records)
    for _ in range(5):
        run_i = aggregator.aggregate(records)
        assert run_i["verdict"] == run1["verdict"]
        assert run_i["aggregation_scores"] == run1["aggregation_scores"]
        assert run_i["decision_explanation"] == run1["decision_explanation"]


def test_threshold_adjustment_behavior():
    """
    Verifies that adjusting heuristic thresholds alters the verdict predictably.
    A passage with entailment=0.60 supports under threshold 0.50,
    but falls to Insufficient Evidence under threshold 0.75.
    """
    record = [make_evidence("ev_1", entail=0.60, contra=0.10, neut=0.30)]

    # 1. Under default threshold (0.50), it is Supported
    agg_lenient = VerdictAggregator(entailment_threshold=0.50)
    res_lenient = agg_lenient.aggregate(record)
    assert res_lenient["verdict"] == VERDICT_SUPPORTED

    # 2. Under strict threshold (0.75), 0.60 does not qualify -> Insufficient Evidence
    agg_strict = VerdictAggregator(entailment_threshold=0.75)
    res_strict = agg_strict.aggregate(record)
    assert res_strict["verdict"] == VERDICT_INSUFFICIENT


def test_unweighted_scores_default_behavior():
    """
    Verifies that default use_weighted_scores=False produces simple arithmetic mean,
    ignoring raw reranker_score variations.
    """
    aggregator = VerdictAggregator(use_weighted_scores=False)
    records = [
        make_evidence("ev_1", entail=0.80, contra=0.10, neut=0.10, reranker_score=10.0),
        make_evidence("ev_2", entail=0.40, contra=0.10, neut=0.50, reranker_score=-5.0),
    ]
    res = aggregator.aggregate(records)

    scores = res["aggregation_scores"]
    expected_mean = (0.80 + 0.40) / 2.0  # 0.60
    assert abs(scores["effective_entailment"] - expected_mean) < 1e-5
    assert abs(scores["mean_entailment"] - expected_mean) < 1e-5


def test_weighted_scores_with_unbounded_negative_cross_encoder_logits():
    """
    Verifies that use_weighted_scores=True safely handles arbitrary, negative,
    and unbounded Cross-Encoder logits via numerically stable softmax.
    """
    aggregator = VerdictAggregator(use_weighted_scores=True)
    records = [
        # Strongly supporting but very low (negative) relevance logit
        make_evidence("ev_1", entail=0.90, contra=0.05, neut=0.05, reranker_score=-10.0),
        # Neutral with zero relevance logit
        make_evidence("ev_2", entail=0.10, contra=0.10, neut=0.80, reranker_score=0.0),
        # Weak entailment with very high (dominant) relevance logit
        make_evidence("ev_3", entail=0.30, contra=0.05, neut=0.65, reranker_score=12.0),
    ]

    res = aggregator.aggregate(records)
    scores = res["aggregation_scores"]

    # All effective scores must be valid probabilities in [0, 1]
    assert 0.0 <= scores["effective_entailment"] <= 1.0
    assert 0.0 <= scores["effective_contradiction"] <= 1.0
    assert 0.0 <= scores["effective_neutral"] <= 1.0

    # Since reranker_score=12.0 dwarfs -10.0 and 0.0 under softmax,
    # the effective entailment must be heavily skewed toward ev_3's entailment (0.30)
    assert abs(scores["effective_entailment"] - 0.30) < 0.05


def test_invalid_input_container_not_a_list():
    aggregator = VerdictAggregator()
    for invalid in ["not_a_list", 12345, None, {"key": "val"}]:
        try:
            aggregator.aggregate(invalid)  # type: ignore
            assert False, f"Expected ValueError for container {invalid}"
        except ValueError as e:
            assert "must be a list" in str(e).lower()


def test_invalid_input_element_not_a_dict():
    aggregator = VerdictAggregator()
    invalid_list = [
        make_evidence("ev_1", 0.8, 0.1, 0.1),
        "not_a_dictionary_item",  # invalid at index 1
    ]
    try:
        aggregator.aggregate(invalid_list)  # type: ignore
        assert False, "Expected ValueError for non-dict element"
    except ValueError as e:
        assert "index 1" in str(e)
        assert "str" in str(e)


def test_invalid_input_missing_scores():
    aggregator = VerdictAggregator()
    missing_scores = [{"evidence_id": "ev_no_scores", "evidence_text": "Sample text"}]
    try:
        aggregator.aggregate(missing_scores)
        assert False, "Expected ValueError for missing NLI score fields"
    except ValueError as e:
        assert "missing required nli score" in str(e).lower()


def test_invalid_input_out_of_range_score():
    aggregator = VerdictAggregator()
    out_of_range = [
        {"evidence_id": "ev_bad", "entailment": 1.25, "contradiction": 0.1, "neutral": 0.1}
    ]
    try:
        aggregator.aggregate(out_of_range)
        assert False, "Expected ValueError for score > 1.0"
    except ValueError as e:
        assert "out of [0, 1] range" in str(e).lower()


def test_invalid_input_non_numeric_score():
    aggregator = VerdictAggregator()
    non_numeric = [
        {"evidence_id": "ev_bad", "entailment": "high_score", "contradiction": 0.1, "neutral": 0.1}
    ]
    try:
        aggregator.aggregate(non_numeric)
        assert False, "Expected ValueError for non-numeric score string"
    except ValueError as e:
        assert "non-numeric" in str(e).lower()


def test_invalid_threshold_initialization():
    for bad_threshold in [-0.1, 1.5, "not_a_number", True]:
        try:
            _ = VerdictAggregator(entailment_threshold=bad_threshold)  # type: ignore
            assert False, f"Expected ValueError for bad threshold {bad_threshold}"
        except ValueError as e:
            assert "numeric" in str(e).lower() or "between 0.0 and 1.0" in str(e).lower()


def test_neutral_dominant_passage_not_classified_as_supporting_or_refuting():
    """
    Verifies mutual exclusivity in passage classification:
    A passage where entailment meets threshold (e.g. 0.52 >= 0.50) but neutral
    is dominant (e.g. 0.60 > 0.52) must NOT be classified as supporting.
    Similarly, a passage where contradiction meets threshold (0.55 >= 0.50) but neutral
    is dominant (0.65 > 0.55) must NOT be classified as contradicting.
    """
    aggregator = VerdictAggregator(entailment_threshold=0.50, contradiction_threshold=0.50)
    records = [
        # Entailment meets 0.50 threshold, but neutral (0.60) exceeds entailment (0.52)
        make_evidence("ev_neut_sup", entail=0.52, contra=0.08, neut=0.60),
        # Contradiction meets 0.50 threshold, but neutral (0.65) exceeds contradiction (0.55)
        make_evidence("ev_neut_ref", entail=0.05, contra=0.55, neut=0.65),
    ]

    result = aggregator.aggregate(records)

    # Neither passage qualifies as active support or active contradiction
    assert len(result["supporting_evidence"]) == 0
    assert len(result["contradicting_evidence"]) == 0
    assert result["aggregation_scores"]["supporting_passages_count"] == 0
    assert result["aggregation_scores"]["contradicting_passages_count"] == 0
    assert result["aggregation_scores"]["neutral_passages_count"] == 2
    assert result["verdict"] == VERDICT_INSUFFICIENT


def test_invalid_temperature_parameter():
    """Verifies that invalid softmax temperature values raise ValueError."""
    # Test aggregator initialization validation
    for bad_temp in [0.0, -1.0, -0.5, float("nan"), float("inf"), float("-inf"), "hot", True]:
        try:
            _ = VerdictAggregator(temperature=bad_temp)  # type: ignore
            assert False, f"Expected ValueError for invalid temperature: {bad_temp}"
        except ValueError as e:
            assert "temperature" in str(e).lower()

    # Test static method validation
    for bad_temp in [0.0, -2.0, float("nan"), float("inf"), "invalid"]:
        try:
            _ = VerdictAggregator._compute_softmax_weights([1.0, 2.0], temperature=bad_temp)  # type: ignore
            assert False, f"Expected ValueError from _compute_softmax_weights for temperature: {bad_temp}"
        except ValueError as e:
            assert "temperature" in str(e).lower()


def test_structured_output_fields_completeness():
    aggregator = VerdictAggregator()
    records = [make_evidence("ev_1", entail=0.85, contra=0.05, neut=0.10)]
    result = aggregator.aggregate(records)

    # Core required fields
    required_keys = {
        "verdict",
        "evidence_count",
        "aggregation_scores",
        "supporting_evidence",
        "supporting_evidence_summary",
        "contradicting_evidence",
        "contradicting_evidence_summary",
        "decision_explanation",
        "thresholds_used",
    }
    assert required_keys.issubset(result.keys())

    # Verdict must be strictly in VALID_VERDICTS
    assert result["verdict"] in VALID_VERDICTS

    # Score sub-dictionary
    scores = result["aggregation_scores"]
    required_score_keys = {
        "mean_entailment",
        "mean_contradiction",
        "mean_neutral",
        "max_entailment",
        "max_contradiction",
        "max_neutral",
        "supporting_passages_count",
        "contradicting_passages_count",
        "neutral_passages_count",
    }
    assert required_score_keys.issubset(scores.keys())

    # Threshold metadata documenting provisional nature and temperature
    assert "provisional heuristic" in result["thresholds_used"]["note"].lower()
    assert "temperature" in result["thresholds_used"]
    assert result["thresholds_used"]["temperature"] == 1.0


# =============================================================================
# TEST RUNNER
# =============================================================================

ALL_TESTS = [
    ("Clear Supported verdict", test_clear_supported_verdict),
    ("Clear Refuted verdict", test_clear_refuted_verdict),
    ("Neutral evidence alone cannot establish Support/Refute", test_neutral_evidence_alone_cannot_establish_support_or_refute),
    ("Conflicting evidence resolves to Insufficient Evidence", test_conflicting_evidence_resolves_to_insufficient_evidence),
    ("Decisive support margin in mixed evidence", test_decisive_support_margin_in_mixed_evidence),
    ("Empty evidence list handling", test_empty_evidence_list_returns_insufficient_evidence),
    ("Deterministic results across multiple runs", test_deterministic_results),
    ("Threshold adjustment behavior", test_threshold_adjustment_behavior),
    ("Unweighted scores default behavior", test_unweighted_scores_default_behavior),
    ("Softmax weighting with negative/unbounded Cross-Encoder logits", test_weighted_scores_with_unbounded_negative_cross_encoder_logits),
    ("Invalid input: container not a list", test_invalid_input_container_not_a_list),
    ("Invalid input: element not a dict", test_invalid_input_element_not_a_dict),
    ("Invalid input: missing NLI scores", test_invalid_input_missing_scores),
    ("Invalid input: score out of range", test_invalid_input_out_of_range_score),
    ("Invalid input: non-numeric score", test_invalid_input_non_numeric_score),
    ("Invalid threshold initialization", test_invalid_threshold_initialization),
    ("Neutral-dominant passage not classified as supporting/refuting", test_neutral_dominant_passage_not_classified_as_supporting_or_refuting),
    ("Invalid temperature parameter validation", test_invalid_temperature_parameter),
    ("Structured output fields completeness", test_structured_output_fields_completeness),
]


def run_all_tests():
    print("=" * 65)
    print("RUNNING TRACEVERIFY VERDICT AGGREGATOR TEST SUITE")
    print("=" * 65)

    passed = 0
    total = len(ALL_TESTS)

    for idx, (test_name, test_fn) in enumerate(ALL_TESTS, 1):
        print(f"\n[Test {idx:02d}/{total:02d}] {test_name}...")
        try:
            test_fn()
            print(f"✓ PASSED: {test_name}")
            passed += 1
        except Exception as e:
            print(f"✗ FAILED: {test_name}")
            print(f"  Error: {e}")
            raise

    print("\n" + "=" * 65)
    print(f"ALL {passed}/{total} VERDICT AGGREGATOR TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    run_all_tests()
