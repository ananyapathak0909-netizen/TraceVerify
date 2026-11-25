"""
TraceVerify: Retrieval Package.

Exposes:
  - EvidenceRetriever: Dense semantic retrieval using FAISS and MiniLM.
  - EvidenceReranker: Cross-Encoder reranking for claim-evidence pairs.
"""

from retrieval.retriever import EvidenceRetriever
from retrieval.reranker import EvidenceReranker

__all__ = [
    "EvidenceRetriever",
    "EvidenceReranker",
]
