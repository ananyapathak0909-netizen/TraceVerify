"""
Unit and Integration Test Suite: Evidence Reranker Engine.

Tests:
  1. Initialization with custom / mock cross-encoder
  2. Scoring and reordering in descending relevance order
  3. Metadata preservation and non-destructive dictionary copying
  4. Configurable candidate_limit and top_k
  5. Handling of empty candidate lists
  6. Independent validation for empty claim
  7. Independent validation for whitespace-only claim
  8. Independent validation for non-string claim
  9. Independent validation for non-list candidates
  10. Independent validation for non-dictionary candidate at index 0
  11. Independent validation for non-dictionary candidate at index 1
  12. Independent validation for invalid top_k (negative and zero)
  13. Independent validation for invalid candidate_limit (negative and zero)
  14. Independent validation for cross-encoder returning fewer scores than candidates
  15. Independent validation for cross-encoder returning more scores than candidates
  16. Cache-independent test verifying prevention of automatic downloads
  17. Cache checking utility behavior (local path vs nonexistent model)
  18. Pipeline integration between EvidenceRetriever and EvidenceReranker
  19. Real model integration (runs if model is cached, cleanly skips if not)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

# IMPORTANT: On macOS Apple Silicon, import torch before importing faiss
import torch
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval import EvidenceReranker, EvidenceRetriever
from config import RERANKER_MODEL_NAME


# =============================================================================
# TEST FIXTURES & MOCK MODELS
# =============================================================================

class MockCrossEncoder:
    """
    Mock Cross-Encoder model that simulates relevance scoring without
    requiring downloaded model weights or internet access.
    Assigns higher scores to texts containing specific keywords.
    """

    def predict(self, pairs: List[List[str]], show_progress_bar: bool = False) -> List[float]:
        scores = []
        for claim, text in pairs:
            claim_words = set(claim.lower().split())
            text_words = set(text.lower().split())
            overlap = len(claim_words.intersection(text_words))
            base_score = 0.1
            score = base_score + (0.3 * overlap)
            scores.append(float(score))
        return scores


class MismatchedScoreMockEncoder:
    """
    Mock Cross-Encoder that intentionally returns an incorrect number of scores
    to test count mismatch validation.
    """

    def __init__(self, returned_count: int):
        self.returned_count = returned_count

    def predict(self, pairs: List[List[str]], show_progress_bar: bool = False) -> List[float]:
        return [0.5] * self.returned_count


def create_sample_candidates() -> List[Dict[str, Any]]:
    """Generates synthetic candidate records matching EvidenceRetriever output format."""
    return [
        {
            "rank": 1,
            "score": 0.75,
            "faiss_id": 101,
            "evidence_id": "ev_101",
            "evidence_text": "Random unrelated text about weather forecasting in winter.",
            "source_url": "https://example.com/weather",
        },
        {
            "rank": 2,
            "score": 0.65,
            "faiss_id": 102,
            "evidence_id": "ev_102",
            "evidence_text": "Astronomical data confirms the Earth revolves around the Sun in an elliptical orbit.",
            "source_url": "https://example.com/astronomy",
        },
        {
            "rank": 3,
            "score": 0.55,
            "faiss_id": 103,
            "evidence_id": "ev_103",
            "evidence_text": "The Sun is at the center of the solar system, orbited by planets including Earth.",
            "source_url": "https://example.com/solar-system",
        },
        {
            "rank": 4,
            "score": 0.45,
            "faiss_id": 104,
            "evidence_id": "ev_104",
            "evidence_text": "A brief mention of planetary science and satellite measurements.",
            "source_url": "https://example.com/planets",
        },
    ]


# =============================================================================
# INDEPENDENT UNIT TESTS
# =============================================================================

def test_initialization_with_custom_model():
    mock_model = MockCrossEncoder()
    reranker = EvidenceReranker(model=mock_model)
    assert reranker.model is not None
    assert reranker.model_name == RERANKER_MODEL_NAME


def test_scoring_and_descending_reordering():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    claim = "The Earth revolves around the Sun."
    candidates = create_sample_candidates()

    reranked = reranker.rerank(claim, candidates, top_k=None, candidate_limit=None)

    assert isinstance(reranked, list)
    assert len(reranked) == len(candidates)

    prev_score = float("inf")
    for r in reranked:
        assert r["reranker_score"] <= prev_score, "Records must be sorted by reranker_score descending"
        prev_score = r["reranker_score"]

    # Candidate with highest keyword overlap (ev_102) should become rank 1
    assert reranked[0]["evidence_id"] == "ev_102"
    assert reranked[0]["rerank_rank"] == 1


def test_metadata_preservation():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    claim = "The Earth revolves around the Sun."
    candidates = create_sample_candidates()
    orig_by_id = {c["evidence_id"]: dict(c) for c in candidates}

    reranked = reranker.rerank(claim, candidates, top_k=None, candidate_limit=None)

    for idx, r in enumerate(reranked):
        # 1-indexed rerank_rank
        assert r["rerank_rank"] == idx + 1
        # Floating point reranker_score
        assert isinstance(r["reranker_score"], float)
        # Original dense retrieval score and rank preserved
        orig = orig_by_id[r["evidence_id"]]
        assert r["score"] == orig["score"]
        assert r["rank"] == orig["rank"]
        # Other metadata preserved
        assert r["evidence_text"] == orig["evidence_text"]
        assert r["source_url"] == orig["source_url"]

    # Ensure caller's original dictionary was not mutated
    assert "reranker_score" not in candidates[0]
    assert "rerank_rank" not in candidates[0]


def test_configurable_candidate_limit_and_top_k():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    claim = "The Earth revolves around the Sun."
    candidates = create_sample_candidates()  # 4 candidates

    # Evaluate only first 2 candidates, return top 1
    limited_reranked = reranker.rerank(claim, candidates, top_k=1, candidate_limit=2)
    assert len(limited_reranked) == 1
    assert limited_reranked[0]["rerank_rank"] == 1
    assert limited_reranked[0]["evidence_id"] in ["ev_101", "ev_102"]


def test_empty_candidate_list_returns_empty():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    result = reranker.rerank("Any valid claim", [])
    assert result == []


def test_empty_claim_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    candidates = create_sample_candidates()
    try:
        reranker.rerank("", candidates)
        assert False, "Should have raised ValueError on empty string claim"
    except ValueError as e:
        assert "cannot be empty" in str(e).lower()


def test_whitespace_claim_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    candidates = create_sample_candidates()
    try:
        reranker.rerank("   \t\n  ", candidates)
        assert False, "Should have raised ValueError on whitespace-only claim"
    except ValueError as e:
        assert "cannot be empty" in str(e).lower()


def test_non_string_claim_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    candidates = create_sample_candidates()
    try:
        reranker.rerank(12345, candidates)  # type: ignore
        assert False, "Should have raised ValueError on non-string claim"
    except ValueError as e:
        assert "must be a string" in str(e).lower()


def test_non_list_candidates_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    try:
        reranker.rerank("Valid claim", "not_a_list")  # type: ignore
        assert False, "Should have raised ValueError on non-list candidates"
    except ValueError as e:
        assert "must be a list" in str(e).lower()


def test_non_dict_candidate_at_index_zero_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    invalid_candidates = [
        12345,  # Non-dict at index 0
        {"evidence_id": "ev_102", "evidence_text": "sample text"},
    ]
    try:
        reranker.rerank("Valid claim", invalid_candidates)  # type: ignore
        assert False, "Should have raised ValueError on non-dict candidate at index 0"
    except ValueError as e:
        assert "index 0" in str(e)
        assert "int" in str(e)


def test_non_dict_candidate_at_index_one_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    invalid_candidates = [
        {"evidence_id": "ev_101", "evidence_text": "sample text"},
        "invalid_string_candidate",  # Non-dict at index 1
    ]
    try:
        reranker.rerank("Valid claim", invalid_candidates)  # type: ignore
        assert False, "Should have raised ValueError on non-dict candidate at index 1"
    except ValueError as e:
        assert "index 1" in str(e)
        assert "str" in str(e)


def test_invalid_top_k_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    candidates = create_sample_candidates()

    # Negative top_k
    try:
        reranker.rerank("Valid claim", candidates, top_k=-1)
        assert False, "Should have raised ValueError on negative top_k"
    except ValueError as e:
        assert "positive integer" in str(e).lower()

    # Zero top_k
    try:
        reranker.rerank("Valid claim", candidates, top_k=0)
        assert False, "Should have raised ValueError on zero top_k"
    except ValueError as e:
        assert "positive integer" in str(e).lower()


def test_invalid_candidate_limit_raises_value_error():
    reranker = EvidenceReranker(model=MockCrossEncoder())
    candidates = create_sample_candidates()

    # Negative candidate_limit
    try:
        reranker.rerank("Valid claim", candidates, candidate_limit=-5)
        assert False, "Should have raised ValueError on negative candidate_limit"
    except ValueError as e:
        assert "positive integer" in str(e).lower()

    # Zero candidate_limit
    try:
        reranker.rerank("Valid claim", candidates, candidate_limit=0)
        assert False, "Should have raised ValueError on zero candidate_limit"
    except ValueError as e:
        assert "positive integer" in str(e).lower()


def test_score_count_mismatch_fewer_scores_raises_runtime_error():
    # 4 candidates provided, mock model returns only 2 scores
    reranker = EvidenceReranker(model=MismatchedScoreMockEncoder(returned_count=2))
    candidates = create_sample_candidates()
    try:
        reranker.rerank("Valid claim", candidates)
        assert False, "Should have raised RuntimeError when model returns fewer scores than candidates"
    except RuntimeError as e:
        assert "mismatch" in str(e).lower()
        assert "4" in str(e) and "2" in str(e)


def test_score_count_mismatch_more_scores_raises_runtime_error():
    # 4 candidates provided, mock model returns 6 scores
    reranker = EvidenceReranker(model=MismatchedScoreMockEncoder(returned_count=6))
    candidates = create_sample_candidates()
    try:
        reranker.rerank("Valid claim", candidates)
        assert False, "Should have raised RuntimeError when model returns more scores than candidates"
    except RuntimeError as e:
        assert "mismatch" in str(e).lower()
        assert "4" in str(e) and "6" in str(e)


def test_prevention_of_automatic_download_when_uncached():
    """
    Verifies that EvidenceReranker never initiates automatic downloads
    for an uncached model identifier under controlled conditions.
    """
    synthetic_uncached_model = "controlled-test-org/uncached-synthetic-cross-encoder-xyz"

    # Verify that the synthetic model is reported as not cached
    assert not EvidenceReranker.is_model_cached(synthetic_uncached_model)

    # Initializing with the uncached model name must raise RuntimeError
    try:
        _ = EvidenceReranker(model_name=synthetic_uncached_model)
        assert False, "Should have raised RuntimeError when model is not cached"
    except RuntimeError as e:
        assert "not found in the local cache" in str(e).lower() or "disabled" in str(e).lower()
        assert "python -c" in str(e)


def test_is_model_cached_utility():
    # 1. Existing local directory should return True
    existing_dir = str(Path(__file__).resolve().parent)
    assert EvidenceReranker.is_model_cached(existing_dir) is True

    # 2. Non-existent path/identifier should return False
    non_existent = "nonexistent-org/model-does-not-exist-12345"
    assert EvidenceReranker.is_model_cached(non_existent) is False


def test_pipeline_integration_with_retriever_and_mock_reranker():
    """
    Tests end-to-end integration between EvidenceRetriever output
    and EvidenceReranker input using a mock cross-encoder.
    """
    retriever = EvidenceRetriever()
    claim = "The Earth revolves around the Sun."
    dense_candidates = retriever.retrieve(claim, top_k=5)
    assert len(dense_candidates) == 5

    reranker = EvidenceReranker(model=MockCrossEncoder())
    reranked = reranker.rerank(claim, dense_candidates, top_k=3)

    assert len(reranked) == 3
    assert reranked[0]["rerank_rank"] == 1
    assert "score" in reranked[0]
    assert "reranker_score" in reranked[0]
    assert "evidence_id" in reranked[0]


def test_real_model_integration_if_cached():
    """
    Separate integration test for the real cross-encoder weights.
    If the model is cached, tests real inference.
    If not cached, cleanly skips without error or silent download.
    """
    if not EvidenceReranker.is_model_cached(RERANKER_MODEL_NAME):
        print(f"\n  [INFO] Real model '{RERANKER_MODEL_NAME}' is not cached locally.")
        print("  [INFO] Skipping real-weight inference test (zero network calls attempted).")
        return

    # If cached, run real model test
    print(f"\n  [INFO] Real model '{RERANKER_MODEL_NAME}' found in cache. Running real inference...")
    real_reranker = EvidenceReranker(model_name=RERANKER_MODEL_NAME)
    claim = "The Earth revolves around the Sun."
    candidates = create_sample_candidates()
    results = real_reranker.rerank(claim, candidates, top_k=2)
    assert len(results) == 2
    assert "reranker_score" in results[0]


# =============================================================================
# TEST RUNNER
# =============================================================================

ALL_TESTS = [
    ("Initialization with custom model", test_initialization_with_custom_model),
    ("Scoring and descending reordering", test_scoring_and_descending_reordering),
    ("Metadata preservation & non-destructive copying", test_metadata_preservation),
    ("Configurable candidate_limit and top_k", test_configurable_candidate_limit_and_top_k),
    ("Empty candidate list returns empty list", test_empty_candidate_list_returns_empty),
    ("Empty claim raises ValueError", test_empty_claim_raises_value_error),
    ("Whitespace claim raises ValueError", test_whitespace_claim_raises_value_error),
    ("Non-string claim raises ValueError", test_non_string_claim_raises_value_error),
    ("Non-list candidates raises ValueError", test_non_list_candidates_raises_value_error),
    ("Non-dict candidate at index 0 raises ValueError", test_non_dict_candidate_at_index_zero_raises_value_error),
    ("Non-dict candidate at index 1 raises ValueError", test_non_dict_candidate_at_index_one_raises_value_error),
    ("Invalid top_k raises ValueError", test_invalid_top_k_raises_value_error),
    ("Invalid candidate_limit raises ValueError", test_invalid_candidate_limit_raises_value_error),
    ("Score count mismatch (fewer scores) raises RuntimeError", test_score_count_mismatch_fewer_scores_raises_runtime_error),
    ("Score count mismatch (more scores) raises RuntimeError", test_score_count_mismatch_more_scores_raises_runtime_error),
    ("Prevention of automatic download when uncached", test_prevention_of_automatic_download_when_uncached),
    ("is_model_cached utility check", test_is_model_cached_utility),
    ("Retriever & mock-reranker pipeline integration", test_pipeline_integration_with_retriever_and_mock_reranker),
    ("Real model integration (conditional)", test_real_model_integration_if_cached),
]


def run_all_tests():
    print("=" * 65)
    print("RUNNING TRACEVERIFY EVIDENCE RERANKER TEST SUITE")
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
    print(f"ALL {passed}/{total} RERANKER TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    run_all_tests()
