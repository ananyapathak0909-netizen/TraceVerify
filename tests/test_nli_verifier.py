"""
Unit and Integration Test Suite: Natural Language Inference (NLI) Verifier.

Tests:
  1. Initialization and invalid parameters
  2. Empty evidence list and invalid inputs
  3. Contradiction, entailment, and neutral label mapping using mocked logits
  4. Batch processing with 5 evidence records and batch_size=2
  5. Prediction count and invalid logits shape validation
  6. Evidence order, metadata preservation, and no input mutation
  7. Empty evidence-text fallback (nli_skipped=True) and mixed records
  8. NaN probability rejection
  9. Offline model loading and device fallback
  10. Optional real-model smoke test (skips if uncached)
"""

import copy
import sys
import unittest
import unittest.mock as mock
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import NLI_MODEL_NAME
from verification.nli_verifier import NLIVerifier


# =============================================================================
# MOCK FIXTURES FOR ISOLATED TESTING
# =============================================================================

class MockOutput:
    """Wrapper to mimic Hugging Face ModelOutput object with a .logits attribute."""
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


def create_mock_nli_components(logits_fn: Callable[[int], torch.Tensor]):
    """
    Creates mock tokenizer and model for deterministic offline testing.
    logits_fn takes the batch size and returns a Tensor of logits.
    """
    mock_tokenizer = mock.MagicMock()

    def tokenize_side_effect(premise_list, hypothesis_list, **kwargs):
        batch_size = len(premise_list)
        return {
            "input_ids": torch.tensor([[1, 2, 3]] * batch_size),
            "attention_mask": torch.tensor([[1, 1, 1]] * batch_size),
        }

    mock_tokenizer.side_effect = tokenize_side_effect

    mock_model = mock.MagicMock()

    def model_forward(**inputs):
        batch_size = inputs["input_ids"].shape[0]
        return MockOutput(logits_fn(batch_size))

    mock_model.side_effect = model_forward
    return mock_tokenizer, mock_model


# =============================================================================
# 1. INITIALIZATION AND INVALID PARAMETERS
# =============================================================================

def test_initialization_and_invalid_parameters():
    """Tests default/custom initialization and validates that bad parameters raise ValueError."""
    # Valid defaults
    verifier = NLIVerifier(lazy_load=True)
    assert verifier.model_name == NLI_MODEL_NAME
    assert verifier.max_length == 256
    assert verifier.batch_size == 16
    assert verifier.device in ("mps", "cpu")

    # Valid custom configuration
    custom = NLIVerifier(
        model_name="custom-repo/nli-model",
        device="cpu",
        max_length=128,
        batch_size=8,
        lazy_load=True,
    )
    assert custom.model_name == "custom-repo/nli-model"
    assert custom.max_length == 128
    assert custom.batch_size == 8
    assert custom.device == "cpu"

    # Invalid batch_size: <= 0, non-int, booleans
    for bad_bs in [0, -1, -16, True, False, "16", 16.5, None]:
        try:
            _ = NLIVerifier(batch_size=bad_bs, lazy_load=True)  # type: ignore
            assert False, f"Expected ValueError for batch_size={bad_bs}"
        except ValueError as e:
            assert "batch_size" in str(e).lower()
            assert "positive integer" in str(e).lower()

    # Invalid max_length: <= 0, non-int, booleans
    for bad_ml in [0, -1, -256, True, False, "256", 128.5, None]:
        try:
            _ = NLIVerifier(max_length=bad_ml, lazy_load=True)  # type: ignore
            assert False, f"Expected ValueError for max_length={bad_ml}"
        except ValueError as e:
            assert "max_length" in str(e).lower()
            assert "positive integer" in str(e).lower()


# =============================================================================
# 2. EMPTY EVIDENCE LIST AND INVALID INPUTS
# =============================================================================

def test_empty_evidence_and_invalid_inputs():
    """Tests empty evidence list handling and invalid claim/candidate input validation."""
    verifier = NLIVerifier(lazy_load=True)

    # Empty evidence list returns [] immediately
    assert verifier.verify("Claim statement", []) == []

    # Invalid claims: empty, whitespace-only, non-string
    for bad_claim in ["", "   ", " \t \n ", 12345, None, ["claim"]]:
        try:
            verifier.verify(bad_claim, [{"evidence_text": "Evidence"}])  # type: ignore
            assert False, f"Expected ValueError for claim: {bad_claim!r}"
        except ValueError as e:
            assert "claim" in str(e).lower()

    # Non-list evidence records
    for bad_records in ["not_a_list", 123, {"text": "evidence"}, None]:
        try:
            verifier.verify("Valid claim", bad_records)  # type: ignore
            assert False, f"Expected ValueError for evidence_records: {bad_records!r}"
        except ValueError as e:
            assert "evidence records must be a list" in str(e).lower()

    # Non-dict candidate element
    candidates = [
        {"evidence_text": "Valid passage 0"},
        "invalid_candidate_string",
        {"evidence_text": "Valid passage 2"},
    ]
    try:
        verifier.verify("Valid claim", candidates)  # type: ignore
        assert False, "Expected ValueError for non-dict candidate at index 1"
    except ValueError as e:
        assert "index 1" in str(e).lower()
        assert "dictionary" in str(e).lower()


# =============================================================================
# 3. CONTRADICTION, ENTAILMENT AND NEUTRAL LABEL MAPPING
# =============================================================================

def test_label_mapping():
    """
    Tests that the 3-class NLI mapping strictly matches:
      - 0: Contradiction
      - 1: Entailment
      - 2: Neutral
    """
    # 0 = Contradiction
    mock_tok, mock_mod = create_mock_nli_components(
        lambda b: torch.tensor([[10.0, 0.0, 0.0]] * b)
    )
    v_contra = NLIVerifier(tokenizer=mock_tok, model=mock_mod, device="cpu", lazy_load=True)
    res_c = v_contra.verify("Claim", [{"evidence_text": "Premise"}])
    assert res_c[0]["predicted_label"] == "contradiction"
    assert res_c[0]["contradiction"] > 0.99
    assert res_c[0]["entailment"] < 0.01
    assert res_c[0]["neutral"] < 0.01
    assert res_c[0]["nli_scores"] == {
        "contradiction": res_c[0]["contradiction"],
        "entailment": res_c[0]["entailment"],
        "neutral": res_c[0]["neutral"],
    }

    # 1 = Entailment
    mock_tok, mock_mod = create_mock_nli_components(
        lambda b: torch.tensor([[0.0, 10.0, 0.0]] * b)
    )
    v_entail = NLIVerifier(tokenizer=mock_tok, model=mock_mod, device="cpu", lazy_load=True)
    res_e = v_entail.verify("Claim", [{"evidence_text": "Premise"}])
    assert res_e[0]["predicted_label"] == "entailment"
    assert res_e[0]["entailment"] > 0.99
    assert res_e[0]["contradiction"] < 0.01
    assert res_e[0]["neutral"] < 0.01

    # 2 = Neutral
    mock_tok, mock_mod = create_mock_nli_components(
        lambda b: torch.tensor([[0.0, 0.0, 10.0]] * b)
    )
    v_neut = NLIVerifier(tokenizer=mock_tok, model=mock_mod, device="cpu", lazy_load=True)
    res_n = v_neut.verify("Claim", [{"evidence_text": "Premise"}])
    assert res_n[0]["predicted_label"] == "neutral"
    assert res_n[0]["neutral"] > 0.99
    assert res_n[0]["contradiction"] < 0.01
    assert res_n[0]["entailment"] < 0.01


# =============================================================================
# 4. BATCH PROCESSING WITH 5 EVIDENCE RECORDS AND BATCH_SIZE=2
# =============================================================================

def test_batch_processing():
    """Tests batch processing of 5 evidence records with batch_size=2 (batches of 2, 2, 1)."""
    batch_sizes_received = []

    def logits_fn(batch_size: int) -> torch.Tensor:
        batch_sizes_received.append(batch_size)
        return torch.tensor([[0.05, 0.90, 0.05]] * batch_size)

    mock_tok, mock_mod = create_mock_nli_components(logits_fn)
    verifier = NLIVerifier(tokenizer=mock_tok, model=mock_mod, device="cpu", batch_size=2, lazy_load=True)
    candidates = [{"evidence_id": f"ev_{i}", "evidence_text": f"Passage {i}"} for i in range(5)]
    results = verifier.verify("Test claim", candidates)

    assert len(results) == 5
    # Batch size chunking must be exactly 2, 2, 1
    assert batch_sizes_received == [2, 2, 1]
    for i, res in enumerate(results):
        assert res["evidence_id"] == f"ev_{i}"
        assert res["predicted_label"] == "entailment"
        assert res["nli_skipped"] is False


# =============================================================================
# 5. PREDICTION COUNT AND INVALID LOGITS SHAPE
# =============================================================================

def test_prediction_count_and_invalid_logits_shape():
    """Tests runtime error detection for invalid logits shape (not 3 classes) and mismatched prediction count."""
    # 1. Invalid logits shape: 2 classes instead of 3
    mock_tok, mock_mod = create_mock_nli_components(lambda b: torch.tensor([[1.0, 0.0]] * b))
    v_shape2 = NLIVerifier(tokenizer=mock_tok, model=mock_mod, lazy_load=True)
    try:
        v_shape2.verify("Claim", [{"evidence_text": "Text"}])
        assert False, "Expected RuntimeError for logits with 2 classes"
    except RuntimeError as e:
        assert "3 nli classes" in str(e).lower()

    # 2. Invalid logits shape: 4 classes instead of 3
    mock_tok, mock_mod = create_mock_nli_components(lambda b: torch.tensor([[1.0, 0.0, 0.0, 0.0]] * b))
    v_shape4 = NLIVerifier(tokenizer=mock_tok, model=mock_mod, lazy_load=True)
    try:
        v_shape4.verify("Claim", [{"evidence_text": "Text"}])
        assert False, "Expected RuntimeError for logits with 4 classes"
    except RuntimeError as e:
        assert "3 nli classes" in str(e).lower()

    # 3. Prediction count mismatch: model returns 1 prediction for batch of 2
    mock_tok_mismatch = mock.MagicMock(
        return_value={"input_ids": torch.tensor([[1], [2]]), "attention_mask": torch.tensor([[1], [1]])}
    )
    mock_mod_mismatch = mock.MagicMock(return_value=MockOutput(torch.tensor([[0.1, 0.8, 0.1]])))
    v_mismatch = NLIVerifier(tokenizer=mock_tok_mismatch, model=mock_mod_mismatch, lazy_load=True)
    try:
        v_mismatch.verify("Claim", [{"evidence_text": "Text 1"}, {"evidence_text": "Text 2"}])
        assert False, "Expected RuntimeError for prediction count mismatch"
    except RuntimeError as e:
        assert "mismatch" in str(e).lower()


# =============================================================================
# 6. EVIDENCE ORDER, METADATA PRESERVATION AND NO INPUT MUTATION
# =============================================================================

def test_evidence_order_metadata_preservation_and_no_mutation():
    """Tests that original evidence ordering and metadata are strictly preserved without mutating inputs."""
    mock_tok, mock_mod = create_mock_nli_components(lambda b: torch.tensor([[0.1, 0.8, 0.1]] * b))
    verifier = NLIVerifier(tokenizer=mock_tok, model=mock_mod, lazy_load=True)

    candidates: List[Dict[str, Any]] = [
        {"evidence_id": "ev_0", "evidence_text": "Text 0", "score": 0.95, "source_url": "https://a.com", "custom_flag": 42},
        {"evidence_id": "ev_1", "evidence_text": "Text 1", "score": 0.85, "source_url": "https://b.com", "custom_flag": 99},
    ]
    # Deep copy to verify inputs are not mutated
    original_snapshot = copy.deepcopy(candidates)

    results = verifier.verify("Claim", candidates)

    assert len(results) == len(candidates)
    for orig, res in zip(candidates, results):
        assert res["evidence_id"] == orig["evidence_id"]
        assert res["evidence_text"] == orig["evidence_text"]
        assert res["score"] == orig["score"]
        assert res["source_url"] == orig["source_url"]
        assert res["custom_flag"] == orig["custom_flag"]
        assert "entailment" in res
        assert "contradiction" in res
        assert "neutral" in res
        assert "nli_scores" in res
        assert "predicted_label" in res

    # Verify input candidates were NOT modified
    assert candidates == original_snapshot
    for item in candidates:
        assert "entailment" not in item
        assert "nli_scores" not in item
        assert "predicted_label" not in item


# =============================================================================
# 7. EMPTY EVIDENCE FALLBACK AND MIXED ACTIVE/EMPTY RECORDS
# =============================================================================

def test_empty_evidence_fallback_and_mixed_records():
    """
    Tests that:
      - All-empty evidence records bypass the model and return fallback values.
      - Mixed active and empty records return correct outputs with preserved order and length.
    """
    call_tracker = mock.MagicMock()

    def logits_fn(batch_size: int) -> torch.Tensor:
        call_tracker(batch_size)
        return torch.tensor([[0.05, 0.90, 0.05]] * batch_size)

    mock_tok, mock_mod = create_mock_nli_components(logits_fn)
    verifier = NLIVerifier(tokenizer=mock_tok, model=mock_mod, lazy_load=True)

    # 1. All-empty evidence: model must not be called
    all_empty = [
        {"evidence_id": "ev_empty_1", "evidence_text": "", "score": 0.50},
        {"evidence_id": "ev_empty_2", "evidence_text": "   \n\t  ", "score": 0.60},
    ]
    fallback_results = verifier.verify("Claim", all_empty)
    assert call_tracker.call_count == 0
    assert len(fallback_results) == 2

    for orig, res in zip(all_empty, fallback_results):
        assert res["evidence_id"] == orig["evidence_id"]
        assert res["score"] == orig["score"]
        assert res["entailment"] == 0.0
        assert res["contradiction"] == 0.0
        assert res["neutral"] == 1.0
        assert res["predicted_label"] == "neutral"
        assert res["nli_skipped"] is True
        assert res["nli_scores"] == {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}

    # 2. Mixed active and empty evidence: length 4
    call_tracker.reset_mock()
    mixed_candidates = [
        {"evidence_id": "mix_0_active", "evidence_text": "First valid passage."},
        {"evidence_id": "mix_1_empty", "evidence_text": ""},
        {"evidence_id": "mix_2_whitespace", "evidence_text": "   \t  "},
        {"evidence_id": "mix_3_active", "evidence_text": "Second valid passage."},
    ]
    mixed_results = verifier.verify("Claim", mixed_candidates)

    assert len(mixed_results) == 4
    # Model should be called only for the 2 active passages
    assert call_tracker.call_count == 1
    assert call_tracker.call_args[0][0] == 2

    # Check indices
    assert mixed_results[0]["evidence_id"] == "mix_0_active"
    assert mixed_results[0]["nli_skipped"] is False
    assert mixed_results[0]["predicted_label"] == "entailment"

    assert mixed_results[1]["evidence_id"] == "mix_1_empty"
    assert mixed_results[1]["nli_skipped"] is True
    assert mixed_results[1]["neutral"] == 1.0
    assert mixed_results[1]["predicted_label"] == "neutral"

    assert mixed_results[2]["evidence_id"] == "mix_2_whitespace"
    assert mixed_results[2]["nli_skipped"] is True
    assert mixed_results[2]["neutral"] == 1.0
    assert mixed_results[2]["predicted_label"] == "neutral"

    assert mixed_results[3]["evidence_id"] == "mix_3_active"
    assert mixed_results[3]["nli_skipped"] is False
    assert mixed_results[3]["predicted_label"] == "entailment"


# =============================================================================
# 8. NAN PROBABILITY REJECTION
# =============================================================================

def test_nan_probability_rejection():
    """Tests that model generating NaN or infinite probabilities raises RuntimeError."""
    mock_tok, mock_mod = create_mock_nli_components(
        lambda b: torch.tensor([[float("nan"), 0.0, 0.0]] * b)
    )
    verifier = NLIVerifier(tokenizer=mock_tok, model=mock_mod, lazy_load=True)

    try:
        verifier.verify("Claim", [{"evidence_text": "Passage text"}])
        assert False, "Expected RuntimeError for NaN probability output"
    except RuntimeError as e:
        assert "invalid" in str(e).lower() or "probability" in str(e).lower()


# =============================================================================
# 9. OFFLINE MODEL LOADING AND DEVICE FALLBACK
# =============================================================================

def test_offline_model_loading_and_device_fallback():
    """Tests offline cache check, prevention of automatic downloads, and compute device fallback."""
    # is_model_cached returns False for non-existent repo
    uncached_model = "nonexistent-synthetic-org/test-model-xyz"
    assert NLIVerifier.is_model_cached(uncached_model) is False

    # Loading uncached model must raise FileNotFoundError without downloading
    try:
        _ = NLIVerifier(model_name=uncached_model, lazy_load=False)
        assert False, "Expected FileNotFoundError for uncached model"
    except FileNotFoundError as e:
        assert "not found in the local cache" in str(e).lower()
        assert "automatic downloading is disabled" in str(e).lower()

    # Device fallback resolution
    verifier = NLIVerifier(lazy_load=True)
    assert verifier._resolve_device("cpu") == "cpu"
    assert verifier._resolve_device("unknown_invalid_device") == "cpu"
    mps_res = verifier._resolve_device("mps")
    assert mps_res in ("mps", "cpu")


# =============================================================================
# 10. OPTIONAL REAL-MODEL SMOKE TEST (SKIPS IF UNCACHED)
# =============================================================================

def test_real_cached_model_smoke_test():
    """
    Optional real-model smoke test executing only if cross-encoder/nli-deberta-v3-base
    is cached locally. Uses raise unittest.SkipTest(...) if uncached.
    """
    if not NLIVerifier.is_model_cached(NLI_MODEL_NAME):
        raise unittest.SkipTest(f"NLI model '{NLI_MODEL_NAME}' is not cached locally.")

    print(f"\n[INFO] Running real cached inference smoke test with '{NLI_MODEL_NAME}'...")
    verifier = NLIVerifier(model_name=NLI_MODEL_NAME, batch_size=2)

    claim = "The Earth revolves around the Sun."
    candidates = [
        {"evidence_id": "ev_sup", "evidence_text": "The Earth orbits around the Sun."},
        {"evidence_id": "ev_ref", "evidence_text": "The Sun revolves around the Earth."},
        {"evidence_id": "ev_skip", "evidence_text": "   "},
    ]

    results = verifier.verify(claim, candidates)
    assert len(results) == 3

    # Entailing evidence
    assert results[0]["evidence_id"] == "ev_sup"
    assert results[0]["nli_skipped"] is False
    assert results[0]["predicted_label"] == "entailment"
    assert results[0]["entailment"] > 0.90

    # Contradicting evidence
    assert results[1]["evidence_id"] == "ev_ref"
    assert results[1]["nli_skipped"] is False
    assert results[1]["predicted_label"] == "contradiction"
    assert results[1]["contradiction"] > 0.90

    # Empty evidence (fallback)
    assert results[2]["evidence_id"] == "ev_skip"
    assert results[2]["nli_skipped"] is True
    assert results[2]["predicted_label"] == "neutral"
    assert results[2]["neutral"] == 1.0


# =============================================================================
# TEST RUNNER (CONTINUES AFTER FAILURES AND REPORTS PASSED/FAILED/SKIPPED)
# =============================================================================

ALL_TESTS = [
    ("Initialization and invalid parameters", test_initialization_and_invalid_parameters),
    ("Empty evidence list and invalid inputs", test_empty_evidence_and_invalid_inputs),
    ("Label mapping (contradiction, entailment, neutral)", test_label_mapping),
    ("Batch processing (5 records, batch_size=2)", test_batch_processing),
    ("Prediction count and invalid logits shape", test_prediction_count_and_invalid_logits_shape),
    ("Evidence order, metadata preservation and no input mutation", test_evidence_order_metadata_preservation_and_no_mutation),
    ("Empty evidence fallback and mixed active/empty records", test_empty_evidence_fallback_and_mixed_records),
    ("NaN probability rejection", test_nan_probability_rejection),
    ("Offline model loading and device fallback", test_offline_model_loading_and_device_fallback),
    ("Real cached model inference smoke test (optional)", test_real_cached_model_smoke_test),
]


def run_all_tests():
    print("=" * 65)
    print("RUNNING TRACEVERIFY NLI VERIFIER TEST SUITE")
    print("=" * 65)

    passed = 0
    failed = 0
    skipped = 0
    total = len(ALL_TESTS)

    for idx, (test_name, test_fn) in enumerate(ALL_TESTS, 1):
        print(f"\n[{idx:02d}/{total:02d}] {test_name}...")
        try:
            test_fn()
            print("  ✓ PASSED")
            passed += 1
        except unittest.SkipTest as e:
            print(f"  ⊘ SKIPPED: {e}")
            skipped += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1

    print("\n" + "=" * 65)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed, {skipped} skipped (total {total})")
    print("=" * 65)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
