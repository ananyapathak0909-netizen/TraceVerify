
"""Process claim-specific live news into relevant evidence passages."""

import logging
import re
from typing import Any, Dict, List

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class LiveEvidenceProcessor:
    """
    Fetches articles, extracts their text, splits them into passages,
    scores passages using the existing MiniLM model, and filters them.
    """

    def __init__(
        self,
        news_fetcher: Any,
        article_extractor: Any,
        evidence_retriever: Any,
        relevance_filter: Any,
        max_articles: int = 5,
        max_passages_per_article: int = 10,
        sentences_per_passage: int = 2,
    ):
        if max_articles <= 0:
            raise ValueError("max_articles must be positive.")
        if max_passages_per_article <= 0:
            raise ValueError("max_passages_per_article must be positive.")
        if sentences_per_passage <= 0:
            raise ValueError("sentences_per_passage must be positive.")

        self.news_fetcher = news_fetcher
        self.article_extractor = article_extractor
        self.evidence_retriever = evidence_retriever
        self.relevance_filter = relevance_filter

        self.max_articles = max_articles
        self.max_passages_per_article = max_passages_per_article
        self.sentences_per_passage = sentences_per_passage

    def _split_passages(self, text: str) -> List[str]:
        """Split article text into short, context-preserving passages."""
        if not isinstance(text, str) or not text.strip():
            return []

        paragraphs = [
            p.strip()
            for p in re.split(r"\n+", text)
            if p.strip()
        ]

        passages = []

        for paragraph in paragraphs:
            sentences = re.split(
                r"(?<=[.!?])\s+(?=[A-Z0-9\"'])",
                paragraph
            )

            sentences = [
                sentence.strip()
                for sentence in sentences
                if len(sentence.strip()) >= 30
            ]

            for i in range(0, len(sentences), self.sentences_per_passage):
                group = sentences[i:i + self.sentences_per_passage]
                passage = " ".join(group).strip()

                if len(passage) >= 50:
                    passages.append(passage)

                if len(passages) >= self.max_passages_per_article:
                    return passages

        return passages

    def _score_passages(
        self,
        claim: str,
        passages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Calculate cosine similarity using the existing MiniLM model."""
        if not passages:
            return []

        model = self.evidence_retriever.model

        claim_embedding = self.evidence_retriever.encode_claim(claim)

        texts = [item["evidence_text"] for item in passages]

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        expected_dim = self.evidence_retriever.embedding_dim

        if embeddings.ndim != 2 or embeddings.shape[1] != expected_dim:
            raise ValueError(
                "Live passage embedding dimension does not match "
                "the existing FAISS embedding dimension."
            )

        faiss.normalize_L2(embeddings)

        scores = np.dot(embeddings, claim_embedding[0])

        scored = []

        for item, score in zip(passages, scores):
            record = item.copy()
            record["score"] = float(score)
            scored.append(record)

        return scored

    def process(self, claim: str, article_limit: int = 5) -> Dict[str, Any]:
        """Retrieve and process live articles for a submitted claim."""
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim must be a non-empty string.")

        if not isinstance(article_limit, int) or isinstance(article_limit, bool):
            raise ValueError("article_limit must be an integer.")

        if not 1 <= article_limit <= self.max_articles:
            raise ValueError(
                f"article_limit must be between 1 and {self.max_articles}."
            )

        articles = self.news_fetcher.fetch(
            claim,
            limit=article_limit,
        )

        extracted_articles = []
        failed_articles = []
        candidates = []

        for article in articles:
            extracted = self.article_extractor.extract(article)

            if extracted.get("extraction_status") != "success":
                failed_articles.append({
                    "title": article.get("title", ""),
                    "url": article.get("url", ""),
                    "error": extracted.get("extraction_error"),
                })
                continue

            extracted_articles.append(extracted)

            article_passages = self._split_passages(
                extracted.get("evidence_text", "")
            )

            for passage_number, passage in enumerate(article_passages, 1):
                candidates.append({
                    "evidence_text": passage,
                    "article_id": extracted.get("article_id"),
                    "article_title": extracted.get("title", ""),
                    "source_url": extracted.get("url", ""),
                    "source_domain": extracted.get("domain", ""),
                    "source_name": extracted.get("source_name", ""),
                    "source_publication_date": (
                        extracted.get("article_published_at")
                        or extracted.get("published_at", "")
                    ),
                    "source_type": "live_news",
                    "passage_number": passage_number,
                })

        scored = self._score_passages(claim, candidates)

        accepted, rejected = self.relevance_filter.filter(
            claim,
            scored,
        )

        accepted.sort(
            key=lambda item: item.get("score", 0.0),
            reverse=True,
        )

        # Do not send multiple identical passages to NLI.
        unique_accepted = []
        seen_text = set()

        for record in accepted:
            normalized = " ".join(
                record["evidence_text"].lower().split()
            )

            if normalized in seen_text:
                continue

            seen_text.add(normalized)
            unique_accepted.append(record)

        return {
            "claim": claim,
            "articles_found": len(articles),
            "articles_extracted": len(extracted_articles),
            "articles_failed": len(failed_articles),
            "passages_generated": len(candidates),
            "passages_accepted": len(unique_accepted),
            "passages_rejected": len(rejected),
            "evidence": unique_accepted,
            "rejected_evidence": rejected,
            "failed_articles": failed_articles,
        }
