"""Integration tests for FastAPI endpoints, caching, routing, and SSE streaming."""

from fastapi.testclient import TestClient

from app.main import app, cache

client = TestClient(app)


def test_ingest_query_and_cache_flow() -> None:
    cache.clear()
    ingest_res = client.post(
        "/v1/ingest",
        json={
            "documents": [
                {
                    "doc_id": "arch-1",
                    "title": "Hybrid RAG Architecture",
                    "content": "Combining BM25 lexical search with dense vector similarity via RRF improves recall.",
                    "source": "docs",
                },
                {
                    "doc_id": "deploy-1",
                    "title": "Docker Deployment Guide",
                    "content": "Deploy FastAPI and Redis containers using docker compose up.",
                    "source": "docs",
                },
            ]
        },
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["indexed_count"] == 2

    q1 = client.post("/v1/query", json={"query": "How to deploy FastAPI with Docker?", "top_k": 2})
    assert q1.status_code == 200
    body1 = q1.json()
    assert body1["cached"] is False
    assert body1["route"] == "procedural_guide"
    assert body1["citations"][0]["doc_id"] == "deploy-1"

    q2 = client.post("/v1/query", json={"query": "How to deploy FastAPI with Docker?", "top_k": 2})
    assert q2.status_code == 200
    assert q2.json()["cached"] is True


def test_streaming_endpoint_emits_sse_events() -> None:
    res = client.post("/v1/query/stream", json={"query": "Hybrid RAG architecture", "top_k": 1})
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    assert "event: done" in res.text
