# Agentic RAG & Eval Engine

Production-grade **Multi-Route Hybrid RAG Service** built with **FastAPI**, **Reciprocal Rank Fusion (BM25 + Vector Similarity)**, **Redis Semantic Caching**, **Server-Sent Events (SSE) Streaming**, and an **Automated LLM/RAG Evaluation Harness**.

## Architecture

```mermaid
flowchart LR
    Q[User Query] --> R[Query Router]
    R --> C{Redis / TTL Cache}
    C -->|Hit| RES[Grounded Response + Citations]
    C -->|Miss| H[Hybrid Retriever: BM25 + Vector RRF]
    H --> S[Grounded Synthesizer / LLM]
    S --> C
    S --> SSE[SSE Token Stream]
    S --> E[Eval Harness: Recall@K, Faithfulness, p95]
```

## Key Engineering Highlights

- **Hybrid Retrieval + RRF:** Combines lexical **BM25** scoring with dense **cosine similarity** via **Reciprocal Rank Fusion** to maximize `Recall@K`.
- **Query Routing:** Classifies queries into `factual_lookup`, `procedural_guide`, or `comparative_analysis` before synthesis.
- **Redis Cache with Zero-Downtime Fallback:** Uses Redis TTL caching when `REDIS_URL` is configured, seamlessly falling back to an in-memory TTL cache in local/test environments.
- **SSE Streaming:** Real-time token streaming via `POST /v1/query/stream` with final structured citation telemetry.
- **Automated Evaluation Suite:** `POST /v1/eval` computes **Recall@K**, **Keyword Coverage**, **Faithfulness**, and **p95 Latency** across ground-truth test cases.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload --app-dir src
```

Or run with Docker Compose (API + Redis):

```bash
docker compose up --build
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness and indexed document count |
| `POST` | `/v1/ingest` | Batch index documents & invalidate stale cache |
| `POST` | `/v1/query` | Routed hybrid RAG query with citations & latency |
| `POST` | `/v1/query/stream` | Server-Sent Events (SSE) streaming response |
| `POST` | `/v1/eval` | Automated Recall@K, faithfulness & p95 eval run |

## Testing & Linting

```bash
ruff check src tests
pytest -v
```
