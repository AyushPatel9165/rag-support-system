"""FastAPI backend for the RAG Customer Support Ticket Resolution System."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from openai import APITimeoutError, OpenAIError
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.ingest import get_chroma_collection, ingest_tickets
from src.pipeline import PipelineResult, SupportRAGPipeline
from src.security import sanitize_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ResolveRequest(BaseModel):
    """Request payload for POST /resolve."""

    complaint: str = Field(..., min_length=1, description="Customer complaint text.")
    top_k: int | None = Field(default=None, ge=1, le=20)
    category: str | None = Field(default=None, description="Optional category filter.")


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    tickets_indexed: int
    llm_provider: str


class IngestResponse(BaseModel):
    """Response payload for POST /ingest."""

    loaded: int
    upserted: int
    collection_total: int


def create_pipeline(settings: Settings | None = None) -> SupportRAGPipeline:
    """Ensure ChromaDB is populated and return an initialized SupportRAGPipeline."""
    cfg = settings or get_settings()
    collection = get_chroma_collection(cfg)
    if collection.count() == 0:
        logger.info("ChromaDB collection is empty; running initial KB ingestion...")
        ingest_tickets(settings=cfg)
    return SupportRAGPipeline(settings=cfg)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize pipeline and settings on application startup."""
    cfg = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = cfg
    if not getattr(app.state, "pipeline", None):
        app.state.pipeline = create_pipeline(cfg)
    yield


app = FastAPI(
    title="RAG Customer Support Ticket Resolution API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_pipeline(request: Request) -> SupportRAGPipeline:
    pipeline: SupportRAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return pipeline


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root URL to interactive Swagger documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health, indexed ticket count, and active LLM provider."""
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    collection = get_chroma_collection(cfg)
    return HealthResponse(
        status="ok",
        tickets_indexed=collection.count(),
        llm_provider=cfg.llm_provider,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: Request) -> IngestResponse:
    """Trigger idempotent ingestion of the CSV knowledge base into ChromaDB."""
    cfg: Settings = getattr(request.app.state, "settings", None) or get_settings()
    try:
        summary = ingest_tickets(settings=cfg)
        return IngestResponse(**summary)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="Knowledge base file not found."
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="Knowledge base data is invalid."
        ) from exc
    except Exception as exc:
        logger.error("Ingestion failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="Knowledge base ingestion failed."
        ) from exc


@app.post("/resolve", response_model=PipelineResult)
def resolve(payload: ResolveRequest, request: Request) -> PipelineResult:
    """Analyze a complaint, retrieve similar tickets, and generate a grounded resolution."""
    try:
        cleaned = sanitize_input(payload.complaint)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="Complaint input is invalid."
        ) from exc

    pipeline = _get_pipeline(request)
    try:
        return pipeline.run(
            complaint=cleaned,
            top_k=payload.top_k,
            category_filter=payload.category,
        )
    except APITimeoutError as exc:
        logger.error("LLM request timed out: %s", exc)
        raise HTTPException(status_code=504, detail="LLM request timed out.") from exc
    except OpenAIError as exc:
        logger.error("Upstream LLM API error (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=502, detail="LLM provider request failed."
        ) from exc
    except RuntimeError as exc:
        logger.error("Configuration error (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail="RAG system configuration error."
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error resolving ticket (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Resolution failed.") from exc
