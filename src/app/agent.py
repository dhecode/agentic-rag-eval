"""Agentic RAG pipeline: query routing, hybrid retrieval, grounded synthesis, and SSE streaming."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

import httpx

from app.cache import QueryCache
from app.config import Settings
from app.models import Citation, QueryResponse
from app.retrieval import HybridRetriever, tokenize


def classify_route(query: str) -> str:
    """Route queries to analytical, procedural, or factual retrieval strategies."""
    q = query.lower()
    if any(word in q for word in ("compare", "difference", "vs", "tradeoff", "architecture")):
        return "comparative_analysis"
    if any(word in q for word in ("how to", "steps", "deploy", "configure", "setup")):
        return "procedural_guide"
    return "factual_lookup"


class AgenticRAGPipeline:
    """Orchestrates query routing, hybrid retrieval, caching, and LLM synthesis."""

    def __init__(self, retriever: HybridRetriever, cache: QueryCache, settings: Settings) -> None:
        self._retriever = retriever
        self._cache = cache
        self._settings = settings

    async def _synthesize(self, query: str, route: str, citations: list[Citation]) -> str:
        if not citations:
            return "No indexed documents matched your query. Please ingest relevant documents first."

        if self._settings.openai_api_key:
            context = "\n\n".join(f"[{c.doc_id}] ({c.title}): {c.snippet}" for c in citations)
            prompt = (
                f"Route: {route}\n"
                f"Answer the user query using ONLY the provided context and cite doc IDs like [doc_id].\n\n"
                f"Context:\n{context}\n\nQuery: {query}"
            )
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{self._settings.openai_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {self._settings.openai_api_key}"},
                    json={
                        "model": self._settings.openai_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

        # Deterministic extractive synthesis when running offline / without API key
        query_terms = set(tokenize(query))
        highlights: list[str] = []
        for c in citations:
            sentences = [s.strip() for s in c.snippet.split(".") if s.strip()]
            ranked = sorted(
                sentences,
                key=lambda s: len(query_terms & set(tokenize(s))),
                reverse=True,
            )
            best = ranked[0] if ranked else c.snippet
            highlights.append(f"{best} [{c.doc_id}]")
        return f"({route}) " + " ".join(highlights)

    async def run(self, query: str, top_k: int = 3, use_cache: bool = True) -> QueryResponse:
        """Execute the full RAG pipeline with optional caching and latency telemetry."""
        start = time.perf_counter()
        route = classify_route(query)

        if use_cache:
            cached = self._cache.get(query, top_k)
            if cached is not None:
                elapsed = round((time.perf_counter() - start) * 1000, 3)
                return QueryResponse(
                    answer=cached["answer"],
                    citations=[Citation(**c) for c in cached["citations"]],
                    cached=True,
                    latency_ms=elapsed,
                    route=cached["route"],
                )

        hits = self._retriever.search(query, top_k=top_k)
        citations = [
            Citation(
                doc_id=doc.doc_id,
                title=doc.title,
                score=score,
                snippet=doc.content[:320],
            )
            for doc, score in hits
        ]
        answer = await self._synthesize(query, route, citations)
        elapsed = round((time.perf_counter() - start) * 1000, 3)

        if use_cache and citations:
            self._cache.set(
                query,
                top_k,
                {
                    "answer": answer,
                    "citations": [c.model_dump() for c in citations],
                    "route": route,
                },
            )

        return QueryResponse(
            answer=answer,
            citations=citations,
            cached=False,
            latency_ms=elapsed,
            route=route,
        )

    async def stream(self, query: str, top_k: int = 3, use_cache: bool = True) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) chunks for real-time streaming responses."""
        result = await self.run(query, top_k=top_k, use_cache=use_cache)
        words = result.answer.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield f"data: {word}{suffix}\n\n"
        yield f"event: done\ndata: {result.model_dump_json()}\n\n"
