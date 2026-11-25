"""
Unit and Integration Test: Evidence Retrieval Engine.

Verifies:
  1. Initialization of EvidenceRetriever using central config
  2. Dense vector encoding and L2 normalization
  3. FAISS top-k retrieval formatting and score descending order
  4. FAISS ID alignment with corresponding CSV records
  5. Configurable top-k parameter
  6. Robust error handling for invalid claims and parameters
"""

import sys
from pathlib import Path

# IMPORTANT: On macOS Apple Silicon, import torch before importing faiss
import torch
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval import EvidenceRetriever
from config import DEFAULT_TOP_K, EMBEDDING_DIM


def test_retriever():
    print("=" * 60)
    print("RUNNING TRACEVERIFY RETRIEVAL ENGINE TESTS")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # 1. Test Initialization
    # -------------------------------------------------------------------------
    print("\n[Test 1/5] Initializing EvidenceRetriever...")
    retriever = EvidenceRetriever()

    assert retriever.index is not None, "FAISS index should not be None"
    assert retriever.index.ntotal == 8091, f"Expected 8091 vectors, got {retriever.index.ntotal}"
    assert retriever.index.d == EMBEDDING_DIM, f"Expected dimension {EMBEDDING_DIM}, got {retriever.index.d}"
    assert len(retriever.evidence_df) == 8091, f"Expected 8091 CSV rows, got {len(retriever.evidence_df)}"
    print(f"✓ Initialized successfully. Index vectors: {retriever.index.ntotal}, Device: {retriever.device}")

    # -------------------------------------------------------------------------
    # 2. Test Claim Encoding & Normalization
    # -------------------------------------------------------------------------
    print("\n[Test 2/5] Testing claim embedding generation and L2 normalization...")
    sample_claim = "The Earth revolves around the Sun."
    emb = retriever.encode_claim(sample_claim)

    assert isinstance(emb, np.ndarray), "Embedding must be a numpy array"
    assert emb.shape == (1, EMBEDDING_DIM), f"Expected shape (1, {EMBEDDING_DIM}), got {emb.shape}"
    norm = np.linalg.norm(emb[0])
    assert np.isclose(norm, 1.0, atol=1e-3), f"Vector should be L2-normalized, norm was {norm}"
    print(f"✓ Embedding generated with shape {emb.shape} and L2 norm = {norm:.4f}")

    # -------------------------------------------------------------------------
    # 3. Test Retrieval with Sample Claim
    # -------------------------------------------------------------------------
    print(f"\n[Test 3/5] Testing top-{DEFAULT_TOP_K} retrieval for claim: '{sample_claim}'...")
    results = retriever.retrieve(sample_claim, top_k=DEFAULT_TOP_K)

    assert isinstance(results, list), "Retrieval results must be a list"
    assert len(results) == DEFAULT_TOP_K, f"Expected {DEFAULT_TOP_K} results, got {len(results)}"

    required_keys = {
        "rank",
        "score",
        "faiss_id",
        "evidence_id",
        "claim_id",
        "evidence_text",
        "question",
        "answer",
        "boolean_explanation",
        "source_url",
        "claim_date",
        "source_medium",
        "label",
    }

    prev_score = float("inf")
    for item in results:
        # Check dictionary keys
        assert required_keys.issubset(item.keys()), f"Missing keys in result: {required_keys - set(item.keys())}"

        # Check score descending order
        assert item["score"] <= prev_score, "Results must be sorted by score descending"
        prev_score = item["score"]

        # Check score bounds for cosine similarity
        assert -1.0 <= item["score"] <= 1.0, f"Score out of range [-1, 1]: {item['score']}"

        # ---------------------------------------------------------------------
        # 4. Verify FAISS ID corresponds exactly to the CSV metadata row
        # ---------------------------------------------------------------------
        faiss_id = item["faiss_id"]
        csv_row = retriever.evidence_df.iloc[faiss_id]
        assert csv_row["evidence_id"] == item["evidence_id"], (
            f"ID mismatch: FAISS row {faiss_id} has evidence_id '{csv_row['evidence_id']}', "
            f"but result dict has '{item['evidence_id']}'"
        )
        assert str(csv_row["evidence_text"]) == item["evidence_text"], "Evidence text mismatch"

    print(f"✓ Retrieved {len(results)} records in descending score order.")
    print("✓ All retrieved records strictly match underlying CSV rows at corresponding FAISS IDs.")

    # Display retrieved results
    print("\nRetrieved Evidence Summary:")
    for r in results:
        print(f"  Rank {r['rank']} | Score: {r['score']:.4f} | FAISS ID: {r['faiss_id']} | Evidence ID: {r['evidence_id']}")
        print(f"    Source: {r['source_url']}")
        text_snippet = r['evidence_text'][:90] + "..." if len(r['evidence_text']) > 90 else r['evidence_text']
        print(f"    Text: {text_snippet}")

    # -------------------------------------------------------------------------
    # 5. Test Configurable top_k and Error Handling
    # -------------------------------------------------------------------------
    print("\n[Test 4/5] Testing configurable top_k (k=3)...")
    results_3 = retriever.retrieve(sample_claim, top_k=3)
    assert len(results_3) == 3, f"Expected 3 results, got {len(results_3)}"
    assert results_3[0]["evidence_id"] == results[0]["evidence_id"], "Rank 1 should be consistent"
    print("✓ Configurable top_k works correctly.")

    print("\n[Test 5/5] Testing error handling for invalid claims and parameters...")
    # Empty string
    try:
        retriever.retrieve("")
        assert False, "Should have raised ValueError on empty string"
    except ValueError as e:
        print(f"✓ Caught expected ValueError on empty claim: {e}")

    # Whitespace only
    try:
        retriever.retrieve("   \n\t  ")
        assert False, "Should have raised ValueError on whitespace claim"
    except ValueError as e:
        print(f"✓ Caught expected ValueError on whitespace claim: {e}")

    # Non-string input
    try:
        retriever.retrieve(12345)  # type: ignore
        assert False, "Should have raised ValueError on non-string claim"
    except ValueError as e:
        print(f"✓ Caught expected ValueError on non-string claim: {e}")

    # Invalid top_k
    try:
        retriever.retrieve(sample_claim, top_k=-1)
        assert False, "Should have raised ValueError on negative top_k"
    except ValueError as e:
        print(f"✓ Caught expected ValueError on negative top_k: {e}")

    try:
        retriever.retrieve(sample_claim, top_k=0)
        assert False, "Should have raised ValueError on zero top_k"
    except ValueError as e:
        print(f"✓ Caught expected ValueError on zero top_k: {e}")

    print("\n" + "=" * 60)
    print("ALL RETRIEVAL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_retriever()
