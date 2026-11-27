
from retrieval.retriever import EvidenceRetriever
from retrieval.bing_news_fetcher import BingNewsFetcher
from retrieval.article_extractor import ArticleExtractor
from verification.relevance_filter import RelevanceFilter
from retrieval.live_evidence_processor import LiveEvidenceProcessor
from verification.nli_verifier import NLIVerifier

claim = "Jensen Huang is the CEO of Nvidia"

print("Loading MiniLM...")
retriever = EvidenceRetriever()

print("Preparing live evidence...")
processor = LiveEvidenceProcessor(
    news_fetcher=BingNewsFetcher(),
    article_extractor=ArticleExtractor(),
    evidence_retriever=retriever,
    relevance_filter=RelevanceFilter(),
    max_articles=5,
)

result = processor.process(claim, article_limit=5)
evidence = result["evidence"]

print("\nAccepted passages:", len(evidence))

if not evidence:
    print("No relevant passages available for NLI.")
    raise SystemExit(0)

print("\nLoading DeBERTa NLI model...")
verifier = NLIVerifier()

print("\nRunning NLI...")
verified = verifier.verify(claim, evidence)

print("\n========== NLI RESULTS ==========")

for i, item in enumerate(verified, 1):
    print(f"\nPASSAGE {i}")
    print("SOURCE:", item.get("source_domain"))
    print("PREDICTION:", item["predicted_label"])
    print("ENTAILMENT:", round(item["entailment"], 4))
    print("CONTRADICTION:", round(item["contradiction"], 4))
    print("NEUTRAL:", round(item["neutral"], 4))
    print("TEXT:", item["evidence_text"][:350])

print("\n========== END RESULTS ==========")
