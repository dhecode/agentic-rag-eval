"""Unit tests for hybrid BM25 + vector retrieval and Reciprocal Rank Fusion."""

from app.models import DocumentInput
from app.retrieval import HybridRetriever


def test_hybrid_retriever_ranks_relevant_doc_first() -> None:
    retriever = HybridRetriever()
    retriever.add_documents(
        [
            DocumentInput(
                doc_id="doc-redis",
                title="Redis Semantic Caching",
                content="Redis caches repeated LLM responses to cut p95 latency and token cost.",
            ),
            DocumentInput(
                doc_id="doc-k8s",
                title="Kubernetes Autoscaling",
                content="Horizontal Pod Autoscaler scales stateless API pods based on CPU usage.",
            ),
        ]
    )

    results = retriever.search("How does Redis reduce LLM latency?", top_k=2)
    assert len(results) == 2
    assert results[0][0].doc_id == "doc-redis"
    assert results[0][1] > 0


def test_hybrid_retriever_empty_corpus() -> None:
    retriever = HybridRetriever()
    assert retriever.search("anything") == []
