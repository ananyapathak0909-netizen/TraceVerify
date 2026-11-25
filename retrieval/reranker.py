"""
TraceVerify: Evidence Reranker Engine.

This module provides the EvidenceReranker class for second-stage re-ranking
of retrieved evidence candidates using a Cross-Encoder relevance model.
"""

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import logging

# IMPORTANT: On macOS Apple Silicon, PyTorch must be imported before FAISS
# to prevent OpenMP library conflict segmentation faults (SIGSEGV).
import torch
from config import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_RERANK_TOP_K,
    RERANKER_MODEL_NAME,
    get_device,
)

logger = logging.getLogger(__name__)


class EvidenceReranker:
    """
    Second-stage evidence reranker that scores and re-ranks claim-evidence pairs
    using a cross-encoder model to capture deep semantic interaction.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = DEFAULT_MAX_SEQ_LENGTH,
        model: Optional[Any] = None,
        lazy_load: bool = False,
    ):
        """
        Initializes the EvidenceReranker.

        Args:
            model_name: Hugging Face model identifier for the cross-encoder.
            device: Compute device ('mps', 'cpu'). If None, automatically detected.
            max_length: Maximum sequence length for cross-encoder tokenization.
            model: Optional pre-loaded model or custom scoring callable. Useful for
                   dependency injection or testing without downloading weights.
            lazy_load: If True, defers model loading until the first rerank call.
        """
        self.model_name = model_name or RERANKER_MODEL_NAME
        self.max_length = max_length

        # Resolve compute device with graceful fallback
        configured_device = device or get_device()
        self.device = self._resolve_device(configured_device)

        self.model = model
        if self.model is None and not lazy_load:
            self.model = self._load_model()

    @staticmethod
    def is_model_cached(model_name: str) -> bool:
        """
        Checks whether model weights and configuration are available locally
        without contacting remote servers or triggering automatic downloads.

        Args:
            model_name: Hugging Face model repo identifier or local directory path.

        Returns:
            True if the model is locally accessible, False otherwise.
        """
        # 1. Local filesystem path check
        if os.path.exists(model_name):
            return True

        # 2. Check Hugging Face hub cache via try_to_load_from_cache
        try:
            from huggingface_hub import try_to_load_from_cache

            res = try_to_load_from_cache(model_name, "config.json")
            if isinstance(res, str) and os.path.exists(res):
                return True
        except Exception:
            pass

        # 3. Check ~/.cache/huggingface/hub/models--... directly
        hub_dirname = "models--" + model_name.replace("/", "--")
        cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface" / "hub"))
        model_dir = cache_root / hub_dirname
        if model_dir.is_dir():
            snapshots_dir = model_dir / "snapshots"
            if snapshots_dir.is_dir() and any(snapshots_dir.iterdir()):
                return True

        return False

    def _resolve_device(self, requested_device: str) -> str:
        """
        Verifies that requested hardware acceleration (e.g. MPS) is truly usable.
        Falls back to CPU safely if device allocation fails.
        """
        if requested_device == "mps":
            try:
                if torch.backends.mps.is_available():
                    _ = torch.zeros(1, device="mps")
                    return "mps"
            except Exception as e:
                logger.warning(
                    "MPS was requested or detected but failed initial tensor check: %s. Falling back to CPU.",
                    e,
                )
        return "cpu"

    def _load_model(self) -> Any:
        """
        Loads the cross-encoder model strictly from the local cache.

        Proactively verifies local cache availability to prevent automatic
        downloading of model weights.
        """
        # Enforce cache check before attempting initialization
        if not self.is_model_cached(self.model_name):
            error_msg = (
                f"Cross-encoder model '{self.model_name}' was not found in the local cache.\n"
                "Automatic downloading is disabled to prevent unintended network requests.\n"
                f"To download this model intentionally, run:\n"
                f"  python -c \"from sentence_transformers import CrossEncoder; CrossEncoder('{self.model_name}')\"\n"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder model '%s' from local cache on %s...", self.model_name, self.device)
            model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device,
                local_files_only=True,
            )
            return model
        except Exception as e:
            error_msg = (
                f"Failed to load cached cross-encoder model '{self.model_name}' on device '{self.device}': {e}"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

    def _ensure_model_loaded(self) -> None:
        """Ensures the model is loaded before scoring."""
        if self.model is None:
            self.model = self._load_model()

    def score_pairs(self, claim: str, evidence_texts: List[str]) -> List[float]:
        """
        Scores a list of (claim, evidence_text) pairs using the cross-encoder.

        Args:
            claim: The claim text.
            evidence_texts: A list of evidence passage strings.

        Returns:
            A list of float relevance scores, exactly one per evidence text.

        Raises:
            RuntimeError: If the number of returned scores does not match
                          the number of evidence pairs.
        """
        if not evidence_texts:
            return []

        self._ensure_model_loaded()

        pairs = [[claim, text] for text in evidence_texts]

        if hasattr(self.model, "predict"):
            raw_scores = self.model.predict(pairs, show_progress_bar=False)
        elif callable(self.model):
            raw_scores = self.model(pairs)
        else:
            raise TypeError(
                f"Loaded model of type {type(self.model).__name__} does not have a 'predict' method "
                "and is not callable."
            )

        # Handle scalar output for single pair
        if hasattr(raw_scores, "tolist"):
            scores = raw_scores.tolist()
        elif isinstance(raw_scores, (list, tuple)):
            scores = list(raw_scores)
        else:
            scores = [float(raw_scores)]

        # Validate that the model returned exactly one score per input pair
        if len(scores) != len(evidence_texts):
            raise RuntimeError(
                f"Cross-encoder score count mismatch: expected {len(evidence_texts)} scores for "
                f"{len(evidence_texts)} evidence pairs, but received {len(scores)} scores."
            )

        return [float(s) for s in scores]

    def rerank(
        self,
        claim: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = DEFAULT_RERANK_TOP_K,
        candidate_limit: Optional[int] = DEFAULT_CANDIDATE_LIMIT,
    ) -> List[Dict[str, Any]]:
        """
        Re-ranks a list of evidence candidates produced by EvidenceRetriever.

        Preserves all original candidate metadata and dense retrieval scores,
        adding 'reranker_score' and 'rerank_rank' fields.

        Args:
            claim: The news claim to evaluate.
            candidates: List of candidate dictionaries produced by EvidenceRetriever.
            top_k: Number of top reranked records to return. If None, returns all evaluated.
            candidate_limit: Maximum number of initial candidates to evaluate. If None,
                             evaluates all candidates provided.

        Returns:
            A new list of evidence candidate dictionaries sorted by reranker_score descending,
            with 'reranker_score' and 'rerank_rank' populated.

        Raises:
            ValueError: If claim is invalid, candidates is not a list, any candidate is not a dict,
                        or top_k / candidate_limit is not positive.
            RuntimeError: If the cross-encoder fails to return exactly one score per candidate.
        """
        # Validate claim
        if not isinstance(claim, str):
            raise ValueError(f"Claim must be a string, got {type(claim).__name__}.")

        cleaned_claim = claim.strip()
        if not cleaned_claim:
            raise ValueError("Claim text cannot be empty or contain only whitespace.")

        # Validate candidates list
        if not isinstance(candidates, list):
            raise ValueError(f"Candidates must be a list of dictionaries, got {type(candidates).__name__}.")

        # Validate that EVERY element in candidates is a dictionary
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                raise ValueError(
                    f"Candidate at index {idx} must be a dictionary, got {type(cand).__name__}."
                )

        if not candidates:
            return []

        # Validate candidate_limit
        if candidate_limit is not None:
            if not isinstance(candidate_limit, int) or candidate_limit <= 0:
                raise ValueError(f"candidate_limit must be a positive integer, got {candidate_limit}.")
            candidate_pool = candidates[:candidate_limit]
        else:
            candidate_pool = candidates

        # Validate top_k
        if top_k is not None:
            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        # Extract evidence texts
        evidence_texts = [
            str(cand.get("evidence_text", "")) for cand in candidate_pool
        ]

        # Compute cross-encoder relevance scores
        scores = self.score_pairs(cleaned_claim, evidence_texts)

        # Validate that exactly one score was produced per candidate in pool
        if len(scores) != len(candidate_pool):
            raise RuntimeError(
                f"Cross-encoder score count mismatch: expected {len(candidate_pool)} scores for "
                f"{len(candidate_pool)} candidates, but received {len(scores)} scores."
            )

        # Build new records preserving all original fields
        scored_records: List[Dict[str, Any]] = []
        for cand, score in zip(candidate_pool, scores):
            # Create a shallow copy to prevent modifying caller's dictionary
            record = dict(cand)
            record["reranker_score"] = float(score)
            scored_records.append(record)

        # Sort by reranker_score descending
        scored_records.sort(key=lambda x: x["reranker_score"], reverse=True)

        # Assign rerank_rank
        for idx, record in enumerate(scored_records):
            record["rerank_rank"] = idx + 1

        # Return requested top_k
        if top_k is not None:
            return scored_records[:top_k]

        return scored_records
