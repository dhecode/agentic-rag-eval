"""Tests for the automated LLM/RAG evaluation harness."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_eval_endpoint_computes_recall_and_faithfulness() -> None:
    client.post(
        "/v1/ingest",
        json={
            "documents": [
                {
                    "doc_id": "eval-doc-1",
                    "title": "Token Bucket Rate Limiting",
                    "content": "Token bucket rate limiting in Redis protects APIs from burst traffic.",
                }
            ]
        },
    )

    res = client.post(
        "/v1/eval",
        json={
            "top_k": 1,
            "cases": [
                {
                    "query": "What protects APIs from burst traffic?",
                    "expected_doc_ids": ["eval-doc-1"],
                    "expected_keywords": ["Redis", "rate limiting"],
                }
            ],
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_cases"] == 1
    assert data["mean_recall_at_k"] == 1.0
    assert data["mean_keyword_coverage"] == 1.0
    assert data["mean_faithfulness"] > 0.5
