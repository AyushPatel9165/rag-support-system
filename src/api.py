"""FastAPI application for the Customer Support Ticket Resolution RAG system."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from src.config import MAX_COMPLAINT_LENGTH, Settings, get_settings
from src.data_loader import load_tickets
from src.embedder import Embedder
from src.guardrails import validate_complaint_length
from src.rag_pipeline import RAGPipeline
from src.schemas import (
    HealthResponse,
    KBStatsResponse,
    ResolveRequest,
    ResolveResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from src.vector_store import VectorStore, format_ticket_for_embedding

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Load KB, build FAISS index, and construct a ready-to-use RAGPipeline."""
    cfg = settings or get_settings()
    tickets = load_tickets(cfg.kb_path)
    embedder = Embedder(model_name=cfg.embed_model)
    texts = [format_ticket_for_embedding(t) for t in tickets]
    embeddings = embedder.encode(texts, normalize=True)

    vector_store = VectorStore()
    vector_store.build(tickets, embeddings)

    return RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        openai_api_key=cfg.openai_api_key,
        model=cfg.openai_model,
        top_k=cfg.top_k,
        confidence_threshold=cfg.confidence_threshold,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the RAG pipeline on application startup."""
    if not getattr(app.state, "pipeline", None):
        logger.info("Initializing Customer Support RAG pipeline...")
        app.state.pipeline = build_pipeline()
        logger.info(
            "Pipeline ready with %d indexed tickets.",
            app.state.pipeline.vector_store.size,
        )
    yield


app = FastAPI(
    title="AI-Powered Customer Support Ticket Resolution System",
    description="RAG-based support ticket resolution API using FAISS, SentenceTransformers, and OpenAI.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_pipeline(request: Request) -> RAGPipeline:
    """Fetch initialized RAGPipeline from FastAPI app state."""
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return pipeline


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.get("/kb/stats", response_model=KBStatsResponse)
def kb_stats(request: Request) -> KBStatsResponse:
    """Return knowledge base ticket count and distinct categories."""
    pipeline = _get_pipeline(request)
    return KBStatsResponse(
        tickets=pipeline.vector_store.size,
        categories=pipeline.vector_store.categories,
    )


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RetrieveRequest, request: Request) -> RetrieveResponse:
    """Debug endpoint returning raw retrieved tickets and similarity scores."""
    try:
        validate_complaint_length(payload.complaint, MAX_COMPLAINT_LENGTH)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pipeline = _get_pipeline(request)
    try:
        tickets = pipeline.retrieve(payload.complaint, top_k=payload.top_k)
        return RetrieveResponse(tickets=tickets)
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {exc}") from exc


@app.post("/resolve", response_model=ResolveResponse)
def resolve(payload: ResolveRequest, request: Request) -> ResolveResponse:
    """Resolve a customer complaint using RAG and guardrails."""
    try:
        validate_complaint_length(payload.complaint, MAX_COMPLAINT_LENGTH)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pipeline = _get_pipeline(request)
    try:
        return pipeline.resolve(
            complaint=payload.complaint,
            top_k=payload.top_k,
            redact_pii_in_reply=payload.redact_pii_in_reply,
        )
    except RuntimeError as exc:
        logger.error("Configuration or runtime error during /resolve: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /resolve")
        raise HTTPException(status_code=500, detail=f"Resolution failed: {exc}") from exc
