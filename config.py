"""
TraceVerify: Central Project Configuration Module.

Provides path resolution, model identifiers, data locations,
and runtime settings relative to the project root directory.
"""

import os
from pathlib import Path

# ==============================================================================
# PROJECT DIRECTORIES (Relative to Project Root)
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

BACKUP_DIR = PROJECT_ROOT / "Colab Backup" / "TraceVerify_backup"
DATA_DIR = PROJECT_ROOT / "data"
RETRIEVAL_DIR = PROJECT_ROOT / "retrieval"
VERIFICATION_DIR = PROJECT_ROOT / "verification"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"
APP_DIR = PROJECT_ROOT / "app"

# ==============================================================================
# MODEL IDENTIFIERS
# ==============================================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

EMBEDDING_DIM = 384
DEFAULT_MAX_SEQ_LENGTH = 256

# ==============================================================================
# DATASET & ASSET PATHS (Original Colab Backup Archive)
# ==============================================================================

# Full / Training Corpus Assets (AVeriTeC)
EVIDENCE_RECORDS_PATH = BACKUP_DIR / "evidence_records.csv"
FAISS_INDEX_PATH = BACKUP_DIR / "averitec_faiss.index"
EMBEDDINGS_PATH = BACKUP_DIR / "evidence_embeddings.npy"

# Development Evaluation Assets (AVeriTeC Dev Set - 500 claims, 1,360 passages)
DEV_EVIDENCE_RECORDS_PATH = BACKUP_DIR / "dev_evidence_records.csv"
DEV_FAISS_INDEX_PATH = BACKUP_DIR / "averitec_dev_faiss.index"
DEV_EMBEDDINGS_PATH = BACKUP_DIR / "dev_evidence_embeddings.npy"

# FEVER Reference Datasets
FEVER_TRAIN_PATH = BACKUP_DIR / "fever_train_clean.csv"
FEVER_DEV_PATH = BACKUP_DIR / "fever_dev_clean.csv"

# Research Checkpoint and Tracking Records
PROJECT_CHECKPOINT_PATH = BACKUP_DIR / "project_checkpoint.json"
EXPERIMENT_TRACKER_PATH = BACKUP_DIR / "experiment_tracker.json"
EXPERIMENT_COMPARISON_PATH = BACKUP_DIR / "TraceVerify_experiment_comparison.csv"

# ==============================================================================
# VERDICT & NLI DEFINITIONS
# ==============================================================================

VERDICT_SUPPORTED = "Supported"
VERDICT_REFUTED = "Refuted"
VERDICT_INSUFFICIENT = "Insufficient Evidence"

VALID_VERDICTS = [
    VERDICT_SUPPORTED,
    VERDICT_REFUTED,
    VERDICT_INSUFFICIENT,
]

# DeBERTa-v3 classification head mapping
NLI_LABEL_MAP = {
    0: "contradiction",
    1: "entailment",
    2: "neutral",
}

# ==============================================================================
# RUNTIME & DEVICE CONFIGURATION
# ==============================================================================

def get_device() -> str:
    """
    Detects and returns the best available PyTorch compute device.
    Prefers Apple Silicon MPS when available, falls back gracefully to CPU.
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
    except (ImportError, AttributeError):
        pass
    return "cpu"


DEFAULT_TOP_K = 5
DEFAULT_RERANK_TOP_K = 3
DEFAULT_CANDIDATE_LIMIT = 10
# ==============================================================================
# LIVE NEWS CONFIGURATION
# ==============================================================================

GDELT_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

NEWS_DEFAULT_QUERY = "latest breaking news"
NEWS_DEFAULT_LIMIT = 15
NEWS_MAX_LIMIT = 50

NEWS_LOOKBACK_HOURS = 72
NEWS_SORT_ORDER = "DateDesc"

LIVE_RETRIEVAL_ENABLED = True
