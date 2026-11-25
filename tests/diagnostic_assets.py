"""
Diagnostic Test: Research Assets & Index Integrity Verification.
Validates existence and dimensions of prebuilt FAISS indexes, embeddings, and corpus CSVs.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import faiss

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    BACKUP_DIR,
    EVIDENCE_RECORDS_PATH,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    DEV_EVIDENCE_RECORDS_PATH,
    DEV_EMBEDDINGS_PATH,
    DEV_FAISS_INDEX_PATH,
    PROJECT_CHECKPOINT_PATH,
)

print("Checking backup directory:", BACKUP_DIR)

required_files = [
    ("evidence_records.csv", EVIDENCE_RECORDS_PATH),
    ("evidence_embeddings.npy", EMBEDDINGS_PATH),
    ("averitec_faiss.index", FAISS_INDEX_PATH),
    ("dev_evidence_records.csv", DEV_EVIDENCE_RECORDS_PATH),
    ("dev_evidence_embeddings.npy", DEV_EMBEDDINGS_PATH),
    ("averitec_dev_faiss.index", DEV_FAISS_INDEX_PATH),
    ("project_checkpoint.json", PROJECT_CHECKPOINT_PATH),
]

print("\nFile check:")
all_found = True
for filename, path in required_files:
    found = path.exists()
    if not found:
        all_found = False
    print(f"{filename}: {'FOUND' if found else 'MISSING'}")

if not all_found:
    print("\nWARNING: Some required files were not found.")

print("\nLoading training assets...")

evidence_df = pd.read_csv(EVIDENCE_RECORDS_PATH)
embeddings = np.load(EMBEDDINGS_PATH)
index = faiss.read_index(str(FAISS_INDEX_PATH))

print("Evidence records:", evidence_df.shape)
print("Embeddings shape:", embeddings.shape)
print("FAISS index size:", index.ntotal)

print("\nLoading development assets...")

dev_evidence_df = pd.read_csv(DEV_EVIDENCE_RECORDS_PATH)
dev_embeddings = np.load(DEV_EMBEDDINGS_PATH)
dev_index = faiss.read_index(str(DEV_FAISS_INDEX_PATH))

print("Dev evidence records:", dev_evidence_df.shape)
print("Dev embeddings shape:", dev_embeddings.shape)
print("Dev FAISS index size:", dev_index.ntotal)

print("\nAsset loading test completed successfully.")
