"""
Diagnostic Test: Natural Language Inference Model Verification.
Tests DeBERTa-v3 cross-encoder classification on premise-hypothesis pairs.
"""

import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NLI_MODEL_NAME, get_device

device = get_device()
print("Loading NLI model on:", device)

tokenizer = AutoTokenizer.from_pretrained(
    NLI_MODEL_NAME,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    NLI_MODEL_NAME,
    local_files_only=True
).to(device)
model.eval()

print("\nModel loaded!")
print("Label mapping:", model.config.id2label)

pairs = [
    (
        "The Earth orbits around the Sun.",
        "The Earth revolves around the Sun."
    ),
    (
        "The Sun revolves around the Earth.",
        "The Earth revolves around the Sun."
    ),
    (
        "The Earth is approximately 4.5 billion years old.",
        "The Earth revolves around the Sun."
    )
]

inputs = tokenizer(
    [p[0] for p in pairs],
    [p[1] for p in pairs],
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    logits = model(**inputs).logits

probabilities = torch.softmax(logits, dim=1)

print("\nNLI results:")

for i, pair in enumerate(pairs):
    scores = probabilities[i].cpu().tolist()
    predicted_class = model.config.id2label[
        int(probabilities[i].argmax().item())
    ]
    print("\nPremise:", pair[0])
    print("Hypothesis:", pair[1])
    print("Prediction:", predicted_class)
    print("Scores:", scores)

print("\nNLI test completed successfully.")
