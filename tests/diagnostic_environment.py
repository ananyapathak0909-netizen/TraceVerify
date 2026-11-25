"""
Diagnostic Test: Local Environment Verification.
Checks runtime library versions, hardware acceleration (MPS/CPU), and FAISS indexing.
"""

import platform
import faiss
import gradio
import numpy as np
import pandas as pd
import sentence_transformers
import torch
import transformers

import sys
from pathlib import Path

# Add project root to sys.path so config can be imported from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_device

print("=" * 40)
print("TRACEVERIFY LOCAL ENVIRONMENT")
print("=" * 40)

print("Python platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("FAISS:", faiss.__version__)
print("Transformers:", transformers.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)
print("Gradio:", gradio.__version__)

print("\nPyTorch device checks:")
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
print("Configured device:", get_device())

if torch.backends.mps.is_available():
    print("Device: Apple Silicon GPU (MPS)")
else:
    print("Device: CPU")

print("\nFAISS test:")

test_index = faiss.IndexFlatL2(3)
test_vectors = np.array([[1, 2, 3]], dtype="float32")
test_index.add(test_vectors)

print("FAISS index size:", test_index.ntotal)

print("\nEnvironment test completed.")
