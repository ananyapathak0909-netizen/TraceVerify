"""
Diagnostic Test: Embedding Model Verification.
Tests Sentence-Transformers model loading and semantic similarity calculation.
"""

import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDING_MODEL_NAME, get_device

device = get_device()
print("Loading embedding model on:", device)

model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=device
)

texts = [
    "India is the world's most populous country.",
    "India has the largest population globally."
]

embeddings = model.encode(
    texts,
    convert_to_numpy=True
)

print("\nEmbedding shape:", embeddings.shape)
print("Device used:", device)
print("Model loaded successfully!")

similarity = model.similarity(
    model.encode(texts[:1]),
    model.encode(texts[1:])
)

print("Semantic similarity:", float(similarity.item()))
print("\nEmbedding test completed successfully.")
