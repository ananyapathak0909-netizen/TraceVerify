
"""
TraceVerify: FastAPI Application

Serves:
- Verification dashboard
- Local and live claim verification API
- Health endpoint
- Latest general-news feed
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from config import EVIDENCE_RECORDS_PATH, FAISS_INDEX_PATH

from retrieval.retriever import EvidenceRetriever
from retrieval.rss_fetcher import RSSNewsFetcher
from retrieval.bing_news_fetcher import BingNewsFetcher
from retrieval.article_extractor import ArticleExtractor
from retrieval.live_evidence_processor import LiveEvidenceProcessor

from verification.pipeline import TraceVerifyPipeline
from verification.relevance_filter import RelevanceFilter


BASE_DIR = Path(__file__).resolve().parent

pipeline: Optional[TraceVerifyPipeline] = None
pipeline_error: Optional[str] = None

news_fetcher: Optional[RSSNewsFetcher] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, pipeline_error, news_fetcher

    news_fetcher = None

    try:
        # Verify local research assets.
        if not EVIDENCE_RECORDS_PATH.exists():
            raise FileNotFoundError(
                f"Evidence corpus not found: {EVIDENCE_RECORDS_PATH}"
            )

        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {FAISS_INDEX_PATH}"
            )

        # General news feed for the dashboard.
        news_fetcher = RSSNewsFetcher()

        # Shared retrieval model and relevance filter.
        # The live processor reuses these instead of loading
        # a second embedding model.
        retriever = EvidenceRetriever()
        relevance_filter = RelevanceFilter()

        # Claim-specific live news retrieval.
        bing_fetcher = BingNewsFetcher()
        article_extractor = ArticleExtractor()

        live_processor = LiveEvidenceProcessor(
            news_fetcher=bing_fetcher,
            article_extractor=article_extractor,
            evidence_retriever=retriever,
            relevance_filter=relevance_filter,
            max_articles=5,
            max_passages_per_article=10,
            sentences_per_passage=2,
        )

        # Combined local + live verification pipeline.
        pipeline = TraceVerifyPipeline(
            retriever=retriever,
            relevance_filter=relevance_filter,
            live_evidence_processor=live_processor,
            enable_live_evidence=True,
        )

        pipeline_error = None

        print("TraceVerify: local and live verification initialized.")

    except Exception as exc:
        pipeline = None
        pipeline_error = str(exc)

        print(f"TraceVerify startup warning: {pipeline_error}")

    yield

    pipeline = None
    news_fetcher = None


app = FastAPI(
    title="TraceVerify",
    description="Evidence-aware news claim verification",
    version="1.2.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class ClaimRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ready" if pipeline is not None else "unavailable",
        "pipeline_loaded": pipeline is not None,
        "live_evidence_enabled": (
            pipeline.enable_live_evidence if pipeline else False
        ),
        "news_fetcher_loaded": news_fetcher is not None,
        "error": pipeline_error,
    }


@app.get("/api/news")
async def get_latest_news(limit: int = 15):
    """Return recent general news articles from configured RSS publishers."""

    if news_fetcher is None:
        raise HTTPException(
            status_code=503,
            detail="News service is not initialized.",
        )

    if limit < 1 or limit > 50:
        raise HTTPException(
            status_code=422,
            detail="Limit must be between 1 and 50.",
        )

    try:
        articles = news_fetcher.fetch(
            limit=limit,
            lookback_hours=72,
        )

        return {
            "status": "success",
            "count": len(articles),
            "lookback_hours": 72,
            "source": "RSS",
            "articles": articles,
        }

    except Exception as exc:
        print(f"News retrieval error: {exc}")

        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve latest news.",
        )


@app.post("/api/analyze")
async def analyze_claim(payload: ClaimRequest):
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"Verification pipeline unavailable: {pipeline_error}",
        )

    try:
        result = pipeline.analyze(
            claim=payload.claim,
            retrieval_top_k=20,
            final_top_k=5,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        )

    except Exception as exc:
        print(f"Analysis error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Claim analysis failed. Check the application logs.",
        )
