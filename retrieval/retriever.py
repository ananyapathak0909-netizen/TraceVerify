"""
TraceVerify: Evidence Retrieval Engine.

This module provides the EvidenceRetriever class for dense semantic retrieval
of news evidence using Sentence-Transformers (MiniLM) and FAISS.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

# IMPORTANT: On macOS Apple Silicon, PyTorch must be imported before FAISS
# to prevent OpenMP library conflict segmentation faults (SIGSEGV).
import torch
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_TOP_K,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    EVIDENCE_RECORDS_PATH,
    FAISS_INDEX_PATH,
    get_device,
)

logger = logging.getLogger(__name__)


class EvidenceRetriever:
    """
    Evidence retrieval engine that maps claims to relevant news evidence passages
    using dense vector search over a pre-indexed FAISS corpus.
    """

    def __init__(
        self,
        index_path: Optional[Union[str, Path]] = None,
        evidence_records_path: Optional[Union[str, Path]] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        embedding_dim: int = EMBEDDING_DIM,
    ):
        """
        Initializes the EvidenceRetriever by loading the FAISS index,
        evidence records CSV, and Sentence-Transformer embedding model.

        Args:
            index_path: Path to the prebuilt FAISS index file.
            evidence_records_path: Path to the evidence records CSV.
            model_name: Hugging Face model identifier for sentence embeddings.
            device: Compute device ('mps', 'cpu'). If None, automatically detected.
            embedding_dim: Expected embedding vector dimension (default: 384).
        """
        self.index_path = Path(index_path or FAISS_INDEX_PATH)
        self.evidence_records_path = Path(evidence_records_path or EVIDENCE_RECORDS_PATH)
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.embedding_dim = embedding_dim

        # Resolve compute device with graceful fallback
        configured_device = device or get_device()
        self.device = self._resolve_device(configured_device)

        # Validate asset existence
        self._validate_asset_paths()

        # Load FAISS index and evidence corpus
        self.index = self._load_index()
        self.evidence_df = self._load_evidence_records()

        # Validate alignment between FAISS index and evidence records
        self._validate_corpus_alignment()

        # Load Sentence-Transformer embedding model
        self.model = self._load_embedding_model()

    def _resolve_device(self, requested_device: str) -> str:
        """
        Verifies that requested hardware acceleration (e.g. MPS) is truly usable.
        Falls back to CPU safely if device allocation fails.
        """
        if requested_device == "mps":
            try:
                if torch.backends.mps.is_available():
                    # Probe MPS with a miniature tensor allocation
                    _ = torch.zeros(1, device="mps")
                    return "mps"
            except Exception as e:
                logger.warning(
                    "MPS was requested or detected but failed initial tensor check: %s. Falling back to CPU.",
                    e,
                )
        return "cpu"

    def _validate_asset_paths(self) -> None:
        """Validates that necessary index and corpus files exist."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index file not found at: {self.index_path}. "
                "Ensure that the original research assets are present."
            )
        if not self.evidence_records_path.exists():
            raise FileNotFoundError(
                f"Evidence records CSV not found at: {self.evidence_records_path}. "
                "Ensure that the evidence records file is present."
            )

    def _load_index(self) -> faiss.Index:
        """Loads and validates the FAISS index."""
        try:
            index = faiss.read_index(str(self.index_path))
        except Exception as e:
            raise RuntimeError(f"Failed to read FAISS index from {self.index_path}: {e}") from e

        if index.d != self.embedding_dim:
            raise ValueError(
                f"FAISS index dimension mismatch: index dimension is {index.d}, "
                f"but expected {self.embedding_dim}."
            )
        return index

    def _load_evidence_records(self) -> pd.DataFrame:
        """Loads and validates the evidence metadata DataFrame."""
        try:
            df = pd.read_csv(self.evidence_records_path)
        except Exception as e:
            raise RuntimeError(f"Failed to read evidence records from {self.evidence_records_path}: {e}") from e

        required_cols = {"evidence_id", "evidence_text"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Evidence records CSV is missing required columns: {missing_cols}"
            )
        return df

    def _validate_corpus_alignment(self) -> None:
        """Ensures the number of FAISS vectors matches the number of CSV rows."""
        if self.index.ntotal != len(self.evidence_df):
            raise ValueError(
                f"Alignment error: FAISS index contains {self.index.ntotal} vectors, "
                f"but evidence records CSV contains {len(self.evidence_df)} rows."
            )

    def _load_embedding_model(self) -> SentenceTransformer:
        """Loads the Sentence-Transformer model on the resolved device."""
        try:
            model = SentenceTransformer(self.model_name, device=self.device)
            return model
        except Exception as primary_error:
            # If loading failed on a non-CPU device, attempt fallback to CPU
            if self.device != "cpu":
                logger.warning(
                    "Failed to load embedding model on '%s' (%s). Retrying on CPU.",
                    self.device,
                    primary_error,
                )
                self.device = "cpu"
                return SentenceTransformer(self.model_name, device="cpu")
            raise RuntimeError(
                f"Failed to load embedding model '{self.model_name}': {primary_error}"
            ) from primary_error

    def encode_claim(self, claim: str) -> np.ndarray:
        """
        Validates, embeds, and L2-normalizes an input claim text.

        The existing FAISS index uses IndexFlatIP (Inner Product) on normalized
        vectors to compute exact cosine similarity. Query vectors must be
        L2-normalized prior to search to maintain consistent scoring.

        Args:
            claim: The natural language claim text.

        Returns:
            A 2D float32 numpy array of shape (1, embedding_dim), L2-normalized.
        """
        if not isinstance(claim, str):
            raise ValueError(f"Claim must be a string, got {type(claim).__name__}.")

        cleaned_claim = claim.strip()
        if not cleaned_claim:
            raise ValueError("Claim text cannot be empty or contain only whitespace.")

        # Compute dense embedding
        embedding = self.model.encode(
            [cleaned_claim],
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        # Verify dimensionality
        if embedding.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: generated vector has dimension {embedding.shape[1]}, "
                f"expected {self.embedding_dim}."
            )

        # Apply L2 normalization for cosine similarity search in IndexFlatIP
        faiss.normalize_L2(embedding)

        return embedding

    def retrieve(
        self,
        claim: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves the top-k most semantically relevant evidence passages for a claim.

        Args:
            claim: The news claim to be verified.
            top_k: Number of evidence passages to return (default: 5).

        Returns:
            A list of dictionary records containing rank, cosine similarity score,
            FAISS index ID, evidence ID, text, source URL, and context metadata.
        """
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        if top_k > self.index.ntotal:
            raise ValueError(
                f"top_k ({top_k}) exceeds total evidence records ({self.index.ntotal})."
            )

        # 1. Encode and normalize claim
        claim_embedding = self.encode_claim(claim)

        # 2. Search FAISS index
        scores, indices = self.index.search(claim_embedding, top_k)

        # 3. Format results with metadata from evidence_df
        results: List[Dict[str, Any]] = []

        for rank_idx in range(top_k):
            faiss_id = int(indices[0][rank_idx])
            similarity_score = float(scores[0][rank_idx])

            # Retrieve metadata row corresponding to the FAISS internal index
            row = self.evidence_df.iloc[faiss_id]

            record: Dict[str, Any] = {
                "rank": rank_idx + 1,
                "score": similarity_score,
                "faiss_id": faiss_id,
                "evidence_id": row["evidence_id"],
                "claim_id": row.get("claim_id", None),
                "evidence_text": str(row["evidence_text"]) if pd.notna(row["evidence_text"]) else "",
                "question": str(row.get("question", "")) if pd.notna(row.get("question")) else "",
                "answer": str(row.get("answer", "")) if pd.notna(row.get("answer")) else "",
                "boolean_explanation": str(row.get("boolean_explanation", "")) if pd.notna(row.get("boolean_explanation")) else "",
                "source_url": str(row.get("source_url", "")) if pd.notna(row.get("source_url")) else "",
                "claim_date": str(row.get("claim_date", "")) if pd.notna(row.get("claim_date")) else "",
                "source_medium": str(row.get("source_medium", "")) if pd.notna(row.get("source_medium")) else "",
                "label": row.get("label", None),
            }

            results.append(record)

        return results
