
from retrieval.retriever import EvidenceRetriever
from retrieval.bing_news_fetcher import BingNewsFetcher
from retrieval.article_extractor import ArticleExtractor
from verification.relevance_filter import RelevanceFilter
from retrieval.live_evidence_processor import LiveEvidenceProcessor

print("Loading MiniLM model...")

retriever = EvidenceRetriever()

processor = LiveEvidenceProcessor(
    news_fetcher=BingNewsFetcher(),
    article_extractor=ArticleExtractor(),
    evidence_retriever=retriever,
    relevance_filter=RelevanceFilter(),
    max_articles=5,
)

claim = "Jensen Huang is the CEO of Nvidia"

print("Processing claim...")

result = processor.process(claim, article_limit=5)

print("\n========== LIVE EVIDENCE REPORT ==========")
print("Articles found:", result["articles_found"])
print("Articles extracted:", result["articles_extracted"])
print("Articles failed:", result["articles_failed"])
print("Passages generated:", result["passages_generated"])
print("Passages accepted:", result["passages_accepted"])
print("Passages rejected:", result["passages_rejected"])

for i, item in enumerate(result["evidence"][:5], 1):
    print("\nACCEPTED PASSAGE", i)
    print("SOURCE:", item["source_domain"])
    print("SIMILARITY:", round(item["score"], 4))
    print("TEXT:", item["evidence_text"][:500])

print("\nFAILED ARTICLES:")
for item in result["failed_articles"]:
    print(item["title"], "->", item["error"])

print("\n========== END REPORT ==========")
