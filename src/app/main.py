"""FastAPI entrypoint for the Agentic RAG & Eval Engine."""

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.agent import AgenticRAGPipeline
from app.cache import QueryCache
from app.config import settings
from app.evals import evaluate_pipeline
from app.models import (
    EvalRequest,
    EvalResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.retrieval import HybridRetriever

app = FastAPI(title=settings.app_name, version="0.1.0")

retriever = HybridRetriever()
cache = QueryCache(redis_url=settings.redis_url, ttl_seconds=settings.cache_ttl_seconds)
pipeline = AgenticRAGPipeline(retriever=retriever, cache=cache, settings=settings)


@app.get("/health")
async def health() -> dict[str, str | int]:
    """Liveness and corpus status check."""
    return {"status": "ok", "indexed_documents": retriever.count}


@app.post("/v1/ingest", response_model=IngestResponse)
async def ingest_documents(payload: IngestRequest) -> IngestResponse:
    """Index a batch of documents into the hybrid retriever and invalidate stale cache."""
    count = retriever.add_documents(payload.documents)
    cache.clear()
    return IngestResponse(indexed_count=count, total_documents=retriever.count)


@app.post("/v1/query", response_model=QueryResponse)
async def query_rag(payload: QueryRequest) -> QueryResponse:
    """Run routed hybrid RAG retrieval and grounded synthesis."""
    return await pipeline.run(payload.query, top_k=payload.top_k, use_cache=payload.use_cache)


@app.post("/v1/query/stream")
async def query_rag_stream(payload: QueryRequest) -> StreamingResponse:
    """Stream grounded RAG tokens over Server-Sent Events (SSE)."""
    return StreamingResponse(
        pipeline.stream(payload.query, top_k=payload.top_k, use_cache=payload.use_cache),
        media_type="text/event-stream",
    )


@app.post("/v1/eval", response_model=EvalResponse)
async def run_evaluations(payload: EvalRequest) -> EvalResponse:
    """Run automated Recall@K, keyword coverage, faithfulness, and p95 latency evaluations."""
    return await evaluate_pipeline(pipeline=pipeline, cases=payload.cases, top_k=payload.top_k)
