# TraceVerify
### An Evidence-Aware and Stability-Based Framework for News Claim Verification

TraceVerify is a research prototype designed to evaluate news claims using semantic evidence retrieval, Natural Language Inference (NLI), source-aware evidence aggregation, and stability analysis.

Rather than relying on a single prediction, TraceVerify retrieves relevant evidence, evaluates relationships between claims and evidence passages, and produces a cautious verification outcome.

## Key Features

- **Semantic Evidence Retrieval:** Uses Sentence-BERT embeddings to identify potentially relevant evidence.
- **FAISS Similarity Search:** Uses normalized embeddings and inner-product similarity for efficient retrieval.
- **Natural Language Inference:** Uses a DeBERTa-based NLI model to classify evidence as supporting, contradicting, or neutral toward a claim.
- **Live News Retrieval:** Retrieves claim-specific news articles through Bing News RSS.
- **Evidence Extraction:** Extracts article content and processes it into evidence passages.
- **Source-Aware Aggregation:** Groups evidence by article and identifiable publisher domain to reduce duplicate influence.
- **Stability Analysis:** Evaluates whether the verdict remains consistent across different evidence-set sizes.
- **Temporal Analysis:** Provides claim-date-based temporal context.
- **Interactive Dashboard:** Presents verdicts, evidence, analysis, and stability information.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Sentence Embeddings | Sentence-BERT |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| NLI Model | nli-deberta-v3-base |
| News Retrieval | Bing News RSS |
| Article Extraction | Trafilatura |
| Testing | Pytest |

## System Architecture

The system follows a multi-stage verification pipeline:

1. **Claim Input:** The user submits a news claim.
2. **Evidence Retrieval:** Relevant passages are retrieved from the available evidence corpus and live news sources.
3. **Semantic Relevance Filtering:** Retrieved passages are evaluated for relevance to the claim.
4. **NLI Classification:** Evidence passages are classified into entailment, contradiction, or neutral relationships.
5. **Source-Aware Aggregation:** Evidence is grouped and aggregated while considering identifiable publisher diversity.
6. **Verdict Generation:** The system produces one of three outcomes:
   - Supported
   - Refuted
   - Insufficient Evidence
7. **Stability Analysis:** The consistency of the verdict is examined across different evidence-set sizes.
8. **Dashboard Presentation:** The results are displayed through the interactive interface.

## Datasets

TraceVerify uses processed datasets for experimentation and evaluation of news claim verification methods.

The following cleaned datasets are currently available in the local project data directory:

| Dataset | Records | File |
|---|---:|---|
| AVeriTeC | 3,567 | `data/averitec/averitec_claims_clean.csv` |
| FEVER | 145,449 | `data/fever/fever_claims_clean.csv` |
| FakeNewsNet | 23,196 | `data/fakenewsnet/fakenewsnet_articles_clean.csv` |
| **Total** | **172,212** | |

### Dataset Descriptions

**1. AVeriTeC**

A real-world claim verification dataset containing claims, original verification labels, justifications, claim dates, speakers, and evidence-related information.

**2. FEVER**

A fact extraction and verification dataset containing claims, verifiability labels, original verification labels, and evidence references.

**3. FakeNewsNet**

A dataset containing news article metadata, article URLs, titles, tweet identifiers, source dataset information, and labels.

### Dataset Processing

The datasets were processed into cleaned CSV files for use in TraceVerify experiments.

The record counts represent the current local processed files and may differ from the original dataset sizes.

### Dataset Licensing and Attribution

The original dataset licences, terms of use, and attribution requirements apply to all derived datasets.

Users should consult the original dataset publications and repositories before reusing or redistributing the data.

The presence of a processed dataset in the local project does not independently grant permission for public redistribution.

## Project Structure

```text
TraceVerify/
│
├── app/
│   ├── main.py
│   ├── static/
│   └── templates/
│
├── retrieval/
│   ├── article_extractor.py
│   ├── bing_news_fetcher.py
│   ├── live_evidence_processor.py
│   ├── news_fetcher.py
│   ├── reranker.py
│   ├── retriever.py
│   └── rss_fetcher.py
│
├── verification/
│   ├── nli_verifier.py
│   ├── pipeline.py
│   ├── relevance_filter.py
│   ├── source_aware_aggregator.py
│   ├── stability_analyzer.py
│   ├── temporal_analyzer.py
│   └── verdict_aggregator.py
│
├── tests/
│
├── data/
│   ├── averitec/
│   │   └── averitec_claims_clean.csv
│   ├── fever/
│   │   └── fever_claims_clean.csv
│   └── fakenewsnet/
│       └── fakenewsnet_articles_clean.csv
│
├── config.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ananyapathak0909-netizen/TraceVerify.git
cd TraceVerify
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
uvicorn app.main:app --reload
```

### 5. Open the dashboard

Visit:

```text
http://127.0.0.1:8000/
```

Health endpoint:

```text
http://127.0.0.1:8000/api/health
```

## Running Tests

Run the test suite from the project root:

```bash
pytest -q
```

The recorded project test run completed with:

**79 passed, 4 warnings.**

The warnings included dependency deprecation and compatibility notices.

## Verification Methodology

### 1. Semantic Similarity

Sentence-BERT converts claims and evidence passages into 384-dimensional vector representations.

The vectors are normalized, allowing FAISS inner-product similarity to represent cosine similarity.

### 2. Natural Language Inference

The NLI model evaluates the relationship between a claim and an evidence passage:

- **Entailment:** The passage supports the claim.
- **Contradiction:** The passage contradicts the claim.
- **Neutral:** The passage does not establish either relationship.

### 3. Source-Aware Aggregation

Evidence is grouped using article identifiers or normalized URLs. This helps reduce the influence of repeated passages from the same article.

Identifiable publisher domains are considered when assessing source diversity.

### 4. Stability Analysis

The system evaluates verdicts across ranked evidence prefixes of different sizes, including 1, 3, 5, and 10 passages.

Stability measures how consistently the system produces the same verdict across these evidence configurations.

**Important:** A stable verdict does not necessarily mean a correct verdict.

## Limitations

TraceVerify is a research prototype, not an authoritative fact-checking service.

Current limitations include:

- Semantic similarity does not guarantee factual relevance.
- NLI predictions can be misleading when retrieved evidence is weak or unrelated.
- Publisher-domain diversity does not necessarily represent editorial independence.
- Live news availability and article extraction depend on external sources.
- Temporal analysis uses available claim-date metadata and does not establish a complete publication timeline.
- A high stability score measures consistency, not factual correctness.
- The prototype has not undergone production-level security hardening.

Users should independently examine the retrieved evidence before drawing conclusions.

## Future Improvements

- Improve claim-specific evidence retrieval and relevance filtering.
- Expand independent and authoritative source coverage.
- Improve temporal reasoning using publication timestamps.
- Evaluate the system on larger and more diverse claim datasets.
- Improve explainability and evidence traceability.
- Strengthen security and deployment readiness.

## Research Disclaimer

TraceVerify is developed for academic and research purposes. Its predictions should not be treated as definitive proof of whether a news claim is true or false.

The framework aims to make automated claim verification more evidence-aware, transparent, and cautious under uncertainty.

---

**Developed as an academic research project.**