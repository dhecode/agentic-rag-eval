"""Automated LLM & RAG evaluation harness (Recall@K, Keyword Coverage, Faithfulness, p95 Latency)."""

from __future__ import annotations

import math

from app.agent import AgenticRAGPipeline
from app.models import EvalCase, EvalCaseResult, EvalResponse
from app.retrieval import tokenize


def compute_faithfulness(answer: str, context_snippets: list[str]) -> float:
    """Measure lexical grounding of the generated answer against retrieved context."""
    answer_tokens = set(tokenize(answer))
    if not answer_tokens or not context_snippets:
        return 0.0
    context_tokens = set()
    for snippet in context_snippets:
        context_tokens.update(tokenize(snippet))
    overlap = len(answer_tokens & context_tokens)
    return round(overlap / len(answer_tokens), 4)


async def evaluate_pipeline(
    pipeline: AgenticRAGPipeline,
    cases: list[EvalCase],
    top_k: int = 3,
) -> EvalResponse:
    """Run an evaluation suite against the RAG pipeline without cache pollution."""
    results: list[EvalCaseResult] = []
    latencies: list[float] = []

    for case in cases:
        response = await pipeline.run(case.query, top_k=top_k, use_cache=False)
        retrieved_ids = {c.doc_id for c in response.citations}
        expected_ids = set(case.expected_doc_ids)
        recall = len(retrieved_ids & expected_ids) / len(expected_ids)

        if case.expected_keywords:
            ans_lower = response.answer.lower()
            matched_kw = sum(1 for kw in case.expected_keywords if kw.lower() in ans_lower)
            kw_cov = matched_kw / len(case.expected_keywords)
        else:
            kw_cov = 1.0

        faithfulness = compute_faithfulness(
            response.answer,
            [c.snippet for c in response.citations],
        )

        latencies.append(response.latency_ms)
        results.append(
            EvalCaseResult(
                query=case.query,
                recall_at_k=round(recall, 4),
                keyword_coverage=round(kw_cov, 4),
                faithfulness=faithfulness,
                latency_ms=response.latency_ms,
            )
        )

    sorted_lat = sorted(latencies)
    p95_idx = max(0, math.ceil(0.95 * len(sorted_lat)) - 1)
    n = len(results)

    return EvalResponse(
        total_cases=n,
        mean_recall_at_k=round(sum(r.recall_at_k for r in results) / n, 4),
        mean_keyword_coverage=round(sum(r.keyword_coverage for r in results) / n, 4),
        mean_faithfulness=round(sum(r.faithfulness for r in results) / n, 4),
        p95_latency_ms=sorted_lat[p95_idx],
        results=results,
    )
