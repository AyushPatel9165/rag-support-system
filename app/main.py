"""FastAPI entrypoint (`uvicorn app.main:app`)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from openai import APITimeoutError, OpenAIError
from pydantic import BaseModel, Field

from app.config import AppSettings, get_app_settings
from app.ingest import (
    TicketRow,
    append_and_index_ticket,
    get_chroma_collection,
    ingest_kb,
)
from app.pipeline import PipelineResponse, SupportPipeline
from app.retriever import HybridRetriever
from app.security import sanitize_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ResolveRequest(BaseModel):
    """Request payload for POST /resolve."""

    complaint: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    category: str | None = Field(default=None)


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    tickets_indexed: int


class IngestResponse(BaseModel):
    """Response payload for POST /ingest."""

    loaded: int
    upserted: int
    collection_total: int


class CreateTicketRequest(BaseModel):
    """Request payload for POST /tickets."""

    ticket_id: str = Field(..., min_length=1, max_length=32)
    complaint: str = Field(..., min_length=5, max_length=4000)
    resolution: str = Field(..., min_length=5, max_length=4000)
    category: str = Field(default="General", min_length=1, max_length=64)
    product: str = Field(default="General", min_length=1, max_length=64)
    priority: str = Field(default="Medium", pattern="^(Low|Medium|High)$")
    resolved_at: str = Field(default="")


class CreateTicketResponse(BaseModel):
    """Response payload for POST /tickets."""

    ticket_id: str
    collection_total: int


def create_pipeline(settings: AppSettings | None = None) -> SupportPipeline:
    """Ensure ChromaDB is populated and construct SupportPipeline."""
    cfg = settings or get_app_settings()
    collection = get_chroma_collection(cfg)
    if collection.count() == 0:
        logger.info("ChromaDB collection empty; running initial KB ingestion...")
        ingest_kb(settings=cfg)
    return SupportPipeline(settings=cfg)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize settings and pipeline on startup."""
    cfg = getattr(app.state, "settings", None) or get_app_settings()
    app.state.settings = cfg
    if not getattr(app.state, "pipeline", None):
        app.state.pipeline = create_pipeline(cfg)
    yield


app = FastAPI(
    title="Customer Support Ticket Resolution RAG API",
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


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root to Swagger docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health and indexed ticket count."""
    cfg: AppSettings = getattr(request.app.state, "settings", None) or get_app_settings()
    return HealthResponse(status="ok", tickets_indexed=get_chroma_collection(cfg).count())


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: Request) -> IngestResponse:
    """Trigger idempotent KB ingestion."""
    cfg: AppSettings = getattr(request.app.state, "settings", None) or get_app_settings()
    pipeline: SupportPipeline | None = getattr(request.app.state, "pipeline", None)
    embedder = pipeline.retriever._embedder if pipeline is not None else None
    try:
        result = ingest_kb(settings=cfg, embedder=embedder)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Knowledge base file not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Knowledge base data is invalid.") from exc
    except Exception as exc:
        logger.error("Ingestion failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Ingestion failed.") from exc

    if pipeline is not None:
        pipeline.retriever = HybridRetriever(settings=cfg, embedder=embedder)
    return IngestResponse(**result)


@app.post("/tickets", response_model=CreateTicketResponse, status_code=201)
def create_ticket(payload: CreateTicketRequest, request: Request) -> CreateTicketResponse:
    """Append a newly resolved ticket to the KB CSV and index it in ChromaDB."""
    cfg: AppSettings = getattr(request.app.state, "settings", None) or get_app_settings()
    pipeline: SupportPipeline | None = getattr(request.app.state, "pipeline", None)
    embedder = pipeline.retriever._embedder if pipeline is not None else None
    row = TicketRow(
        ticket_id=payload.ticket_id.strip(),
        complaint=payload.complaint.strip(),
        resolution=payload.resolution.strip(),
        category=payload.category.strip(),
        product=payload.product.strip(),
        priority=payload.priority,
        resolved_at=payload.resolved_at.strip(),
    )
    try:
        total = append_and_index_ticket(row, settings=cfg, embedder=embedder)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Ticket creation failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Failed to add ticket.") from exc

    if pipeline is not None:
        pipeline.retriever = HybridRetriever(settings=cfg, embedder=embedder)
    return CreateTicketResponse(ticket_id=row.ticket_id, collection_total=total)


@app.post("/resolve", response_model=PipelineResponse)
def resolve(payload: ResolveRequest, request: Request) -> PipelineResponse:
    """Analyze complaint, retrieve similar tickets via hybrid search, and generate solution."""
    cfg: AppSettings = getattr(request.app.state, "settings", None) or get_app_settings()
    try:
        cleaned = sanitize_input(payload.complaint, max_length=cfg.max_complaint_length)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pipeline: SupportPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not initialized.")

    try:
        return pipeline.resolve(
            complaint=cleaned,
            top_k=payload.top_k,
            category_filter=payload.category,
        )
    except APITimeoutError as exc:
        logger.error("LLM request timed out")
        raise HTTPException(status_code=504, detail="LLM request timed out.") from exc
    except OpenAIError as exc:
        logger.error("Upstream LLM error (%s)", type(exc).__name__)
        raise HTTPException(status_code=502, detail="LLM provider request failed.") from exc
    except RuntimeError as exc:
        logger.error("Configuration error (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Configuration error.") from exc
    except Exception as exc:
        logger.error("Unexpected resolution error (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Resolution failed.") from exc
