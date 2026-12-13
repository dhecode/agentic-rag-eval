# Hybrid retrieval and evaluation

A FastAPI experiment in finding relevant passages and checking the answers they support. The useful question here is whether combining two rankings improves retrieval on a fixed set of questions.

## How a query travels

1. The router selects a query type. The cache key uses the trimmed, lowercased query and the requested result count. Paraphrases can miss the cache. See [cache.py](src/app/cache.py).
2. [The retriever](src/app/retrieval.py) combines BM25 with cosine similarity over deterministic hashed token vectors. Reciprocal rank fusion merges the two result lists. Both rankings depend on vocabulary overlap. The vectors do not come from a pretrained language model.
3. [The pipeline](src/app/agent.py) builds an answer from retrieved passages. The offline path selects text from the source material. Use the streaming endpoint to inspect incremental output.

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --app-dir src
```

On Windows use `.venv\Scripts\activate` for activation. For the API with Redis use `docker compose up --build`. Open http://localhost:8000/docs to inspect the request schemas.

| Endpoint | Purpose |
| --- | --- |
| GET /health | Check service state and document count |
| POST /v1/ingest | Index sample documents |
| POST /v1/query | Inspect an answer and citations |
| POST /v1/query/stream | Stream a response over SSE |
| POST /v1/eval | Evaluate labelled queries |

## Reading the results

Compare Recall@K, keyword coverage and p95 latency on the same examples. The field called `faithfulness` in [evals.py](src/app/evals.py) measures the fraction of unique answer tokens found in the retrieved context. A sentence can reverse the meaning of a passage while reusing almost every word. Check important claims against the source.

Run `pytest -v` for tests and `ruff check src tests` for linting.
