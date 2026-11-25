"""
TraceVerify: Natural Language Inference (NLI) Verification Engine.

This module provides the NLIVerifier class for scoring claim-evidence pairs
using a sequence classification Cross-Encoder (DeBERTa-v3 NLI):
  - 0: Contradiction
  - 1: Entailment
  - 2: Neutral
"""

import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    DEFAULT_MAX_SEQ_LENGTH,
    NLI_LABEL_MAP,
    NLI_MODEL_NAME,
    get_device,
)

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 16


class NLIVerifier:
    """
    NLI verification engine that computes entailment, contradiction, and neutral
    probabilities for claim-evidence pairs using DeBERTa-v3 sequence classification.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = DEFAULT_MAX_SEQ_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        tokenizer: Optional[Any] = None,
        model: Optional[Any] = None,
        lazy_load: bool = False,
    ):
        """
        Initializes the NLIVerifier.

        Args:
            model_name: Hugging Face repo id or local path (default: NLI_MODEL_NAME).
            device: Compute device ('mps', 'cpu'). Auto-detected if None.
            max_length: Maximum tokenization sequence length.
            batch_size: Inference batch size across evidence passages.
            tokenizer: Pre-initialized tokenizer (for dependency injection/mocking).
            model: Pre-initialized model (for dependency injection/mocking).
            lazy_load: If True, defers loading weights until the first verify call.
        """
        self._validate_init_params(max_length, batch_size)

        self.model_name = model_name or NLI_MODEL_NAME
        self.max_length = max_length
        self.batch_size = batch_size

        self.device = self._resolve_device(device or get_device())
        self.tokenizer = tokenizer
        self.model = model

        if (self.tokenizer is None or self.model is None) and not lazy_load:
            self._load_model()

    @staticmethod
    def _validate_init_params(max_length: int, batch_size: int) -> None:
        """Validates that max_length and batch_size are positive integers, strictly rejecting booleans."""
        for name, val in [("max_length", max_length), ("batch_size", batch_size)]:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, got {val} ({type(val).__name__})."
                )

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
        if os.path.exists(model_name):
            return True
        try:
            from huggingface_hub import try_to_load_from_cache

            res = try_to_load_from_cache(model_name, "config.json")
            if isinstance(res, str) and os.path.exists(res):
                return True
        except Exception:
            pass

        hub_dirname = "models--" + model_name.replace("/", "--")
        cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface" / "hub"))
        model_dir = cache_root / hub_dirname
        if model_dir.is_dir():
            snapshots = model_dir / "snapshots"
            if snapshots.is_dir() and any(snapshots.iterdir()):
                return True
        return False

    def _resolve_device(self, requested_device: str) -> str:
        """
        Validates the requested compute device and ensures safe fallback to CPU
        if Apple Silicon MPS is requested but unavailable.
        """
        if requested_device == "mps":
            try:
                if torch.backends.mps.is_available():
                    return "mps"
            except Exception:
                pass
            return "cpu"
        return "cpu"

    def _load_model(self) -> None:
        """
        Loads the DeBERTa tokenizer and sequence classification model strictly
        from the local cache with network downloads disabled.
        """
        if not self.is_model_cached(self.model_name):
            raise FileNotFoundError(
                f"NLI model '{self.model_name}' was not found in the local cache. "
                "Automatic downloading is disabled to prevent unintended network requests. "
                "Ensure model weights are cached before initialization."
            )

        try:
            if self.tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
            if self.model is None:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                ).to(self.device)
                self.model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load NLI model '{self.model_name}': {e}") from e

    def verify(
        self,
        claim: str,
        evidence_records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Runs NLI inference on claim-evidence pairs and adds NLI probabilities.

        Args:
            claim: Claim statement (treated as the hypothesis in NLI).
            evidence_records: List of evidence candidate dictionaries (treated as premises).

        Returns:
            List of non-destructively enriched evidence dictionaries containing:
              - entailment: float probability [0, 1]
              - contradiction: float probability [0, 1]
              - neutral: float probability [0, 1]
              - nli_scores: dict containing entailment, contradiction, neutral
              - predicted_label: dominant label ('entailment', 'contradiction', 'neutral')
              - nli_skipped: bool (True for empty/whitespace fallback, False for model inference)
        """
        # 1. Validate the claim and evidence_records input
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a non-empty string.")
        if not isinstance(evidence_records, list):
            raise ValueError(f"Evidence records must be a list, got {type(evidence_records).__name__}.")

        # 2. Return an empty list immediately when there are no evidence records
        if not evidence_records:
            return []

        # 3. Validate that every evidence record is a dictionary
        for idx, rec in enumerate(evidence_records):
            if not isinstance(rec, dict):
                raise ValueError(
                    f"Evidence candidate at index {idx} must be a dictionary, got {type(rec).__name__}."
                )

        # 4. Partition evidence records into active vs skipped records
        active_indices: List[int] = []
        skipped_indices: List[int] = []

        for idx, rec in enumerate(evidence_records):
            raw_text = str(rec.get("evidence_text", rec.get("text", "")))
            if raw_text.strip():
                active_indices.append(idx)
            else:
                skipped_indices.append(idx)

        # 5. Initialize an output list with the same length and ordering as the original evidence records
        results: List[Optional[Dict[str, Any]]] = [None] * len(evidence_records)

        # 6. Populate skipped records with explicit fallback values
        for idx in skipped_indices:
            fallback = evidence_records[idx].copy()
            fallback["entailment"] = 0.0
            fallback["contradiction"] = 0.0
            fallback["neutral"] = 1.0
            fallback["nli_scores"] = {
                "entailment": 0.0,
                "contradiction": 0.0,
                "neutral": 1.0,
            }
            fallback["predicted_label"] = "neutral"
            fallback["nli_skipped"] = True
            results[idx] = fallback

        # 7. If active records exist, load the model if necessary and process ONLY active records in batches
        if active_indices:
            if self.tokenizer is None or self.model is None:
                self._load_model()

            active_texts = [
                str(evidence_records[i].get("evidence_text", evidence_records[i].get("text", "")))
                for i in active_indices
            ]
            active_claims = [claim] * len(active_texts)

            active_probs: List[List[float]] = []

            # 8. For every batch
            for i in range(0, len(active_texts), self.batch_size):
                batch_prem = active_texts[i : i + self.batch_size]
                batch_hypo = active_claims[i : i + self.batch_size]
                current_batch_size = len(batch_prem)

                # Tokenize evidence as premise and claim as hypothesis
                inputs = self.tokenizer(
                    batch_prem,
                    batch_hypo,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                # Move inputs to the selected device
                if hasattr(inputs, "to"):
                    inputs = inputs.to(self.device)
                elif isinstance(inputs, dict):
                    inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

                # Run inference under torch.no_grad()
                with torch.no_grad():
                    output = self.model(**inputs)
                    logits = output.logits if hasattr(output, "logits") else output

                    # 1. Single check for shape (current_batch_size, 3)
                    if (
                        not isinstance(logits, torch.Tensor)
                        or logits.dim() != 2
                        or logits.size(1) != 3
                        or logits.size(0) != current_batch_size
                    ):
                        actual_shape = (
                            tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits).__name__
                        )
                        raise RuntimeError(
                            f"Logits shape mismatch: expected model logits with shape ({current_batch_size}, 3) for 3 NLI classes, got {actual_shape}."
                        )

                    # 2. Calculate softmax once per batch
                    batch_probs = torch.softmax(logits, dim=1).cpu().tolist()

                # 5. Validate probabilities during batch inference
                for p in batch_probs:
                    for val in p:
                        if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
                            raise RuntimeError(
                                f"Model generated invalid probability: {val} (must be a finite number in [0, 1])."
                            )

                # 3. Append each prediction exactly once
                active_probs.extend(batch_probs)

            # 9. Verify that the number of predictions equals the number of active records
            if len(active_probs) != len(active_indices):
                raise RuntimeError(
                    f"Mismatch between number of active evidence records ({len(active_indices)}) "
                    f"and model predictions ({len(active_probs)})."
                )

            # 10. Enrich the corresponding original records non-destructively
            for k in range(len(active_indices)):
                idx = active_indices[k]
                p = active_probs[k]

                # Index 0 = contradiction, Index 1 = entailment, Index 2 = neutral
                contra = float(p[0])
                entail = float(p[1])
                neut = float(p[2])

                enriched = evidence_records[idx].copy()
                enriched["contradiction"] = contra
                enriched["entailment"] = entail
                enriched["neutral"] = neut
                enriched["nli_scores"] = {
                    "contradiction": contra,
                    "entailment": entail,
                    "neutral": neut,
                }

                # Set predicted_label using NLI_LABEL_MAP
                scores_list = [contra, entail, neut]
                max_idx = scores_list.index(max(scores_list))
                enriched["predicted_label"] = NLI_LABEL_MAP.get(max_idx, "unknown")

                # Set nli_skipped = False
                enriched["nli_skipped"] = False

                results[idx] = enriched

        # 11. Verify that no output position is missing
        if len(results) != len(evidence_records) or any(r is None for r in results):
            raise RuntimeError(
                f"Incomplete output results: expected {len(evidence_records)} items, "
                f"got {len(results)} with missing entries."
            )

        # 12. Return results in exactly the same order as the input evidence_records
        return results  # type: ignore[return-value]
