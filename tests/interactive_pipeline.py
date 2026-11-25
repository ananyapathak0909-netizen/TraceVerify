"""
Temporary Interactive Verification Pipeline Prototype.

NOTE: This is a diagnostic pipeline script preserved from early local testing.
It performs:
  1. Dense retrieval using FAISS + all-MiniLM-L6-v2
  2. Pairwise NLI score computation using nli-deberta-v3-base

Full verdict synthesis, reranking, and stability analysis will be implemented
in dedicated modular packages (retrieval/ and verification/).
"""

import sys
from pathlib import Path

# IMPORTANT: On macOS Apple Silicon, torch MUST be imported before faiss
# to avoid OpenMP library conflict segmentation faults (SIGSEGV).
import torch
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_TOP_K,
    EVIDENCE_RECORDS_PATH,
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL_NAME,
    NLI_MODEL_NAME,
    get_device,
)

DEVICE = get_device()

# ==============================
# LOAD EXISTING ASSETS
# ==============================

print("Loading existing TraceVerify assets from central config...")

evidence_df = pd.read_csv(EVIDENCE_RECORDS_PATH)
index = faiss.read_index(str(FAISS_INDEX_PATH))

# ==============================
# LOAD EMBEDDING MODEL
# ==============================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=DEVICE,
)

# ==============================
# LOAD NLI MODEL
# ==============================

print("Loading NLI model...")

tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
nli_model = AutoModelForSequenceClassification.from_pretrained(
    NLI_MODEL_NAME
).to(DEVICE)
nli_model.eval()

# ==============================
# CLAIM INPUT
# ==============================

claim = input("\nEnter a claim to verify: ")

# ==============================
# CLAIM EMBEDDING
# ==============================

print("\nEncoding claim...")

claim_embedding = embedding_model.encode(
    [claim],
    convert_to_numpy=True
).astype("float32")

# Existing FAISS index uses normalized embeddings.
faiss.normalize_L2(claim_embedding)

# ==============================
# RETRIEVE EVIDENCE
# ==============================

print(f"\nRetrieving top {DEFAULT_TOP_K} evidence passages...")

scores, indices = index.search(
    claim_embedding,
    DEFAULT_TOP_K
)

retrieved_records = evidence_df.iloc[indices[0]].copy()

# ==============================
# NLI
# ==============================

print("\nRunning NLI...")

evidence_texts = (
    retrieved_records["evidence_text"]
    .fillna("")
    .astype(str)
    .tolist()
)

inputs = tokenizer(
    evidence_texts,
    [claim] * len(evidence_texts),
    padding=True,
    truncation=True,
    max_length=DEFAULT_MAX_SEQ_LENGTH,
    return_tensors="pt"
).to(DEVICE)

with torch.no_grad():
    logits = nli_model(**inputs).logits

probabilities = torch.softmax(logits, dim=1).cpu().numpy()

# Model mapping verified previously:
# 0 = contradiction
# 1 = entailment
# 2 = neutral

# ==============================
# DISPLAY RESULTS
# ==============================

print("\n" + "=" * 60)
print("TRACEVERIFY LOCAL TEST")
print("=" * 60)

print("\nClaim:", claim)

for i in range(len(retrieved_records)):
    row = retrieved_records.iloc[i]

    contradiction = probabilities[i][0]
    entailment = probabilities[i][1]
    neutral = probabilities[i][2]

    predicted_label = [
        "Contradiction",
        "Entailment",
        "Neutral"
    ][np.argmax(probabilities[i])]

    print("\n" + "-" * 60)
    print(f"Evidence {i + 1}")
    print("-" * 60)

    print("Evidence:", row["evidence_text"])
    print("Source:", row.get("source_url", "Unavailable"))
    print("Similarity score:", float(scores[0][i]))

    print("NLI prediction:", predicted_label)
    print(f"Contradiction: {contradiction:.4f}")
    print(f"Entailment:    {entailment:.4f}")
    print(f"Neutral:        {neutral:.4f}")

print("\n" + "=" * 60)
print("LOCAL RETRIEVAL + NLI TEST COMPLETED")
print("=" * 60)
