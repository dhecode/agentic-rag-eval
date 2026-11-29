"""Pydantic schemas for ingestion, querying, and automated evaluations."""

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    """A single document to index into the hybrid retriever."""

    doc_id: str = Field(..., min_length=1, description="Unique document identifier")
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual")


class IngestRequest(BaseModel):
    """Batch document ingestion payload."""

    documents: list[DocumentInput] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    """Result of indexing a batch of documents."""

    indexed_count: int
    total_documents: int


class QueryRequest(BaseModel):
    """User query payload for the RAG pipeline."""

    query: str = Field(..., min_length=2)
    top_k: int = Field(default=3, ge=1, le=20)
    use_cache: bool = Field(default=True)


class Citation(BaseModel):
    """Retrieved document chunk supporting an answer."""

    doc_id: str
    title: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    """Grounded answer with citations, cache status, and latency telemetry."""

    answer: str
    citations: list[Citation]
    cached: bool
    latency_ms: float
    route: str


class EvalCase(BaseModel):
    """A single ground-truth evaluation test case."""

    query: str = Field(..., min_length=2)
    expected_doc_ids: list[str] = Field(..., min_length=1)
    expected_keywords: list[str] = Field(default_factory=list)


class EvalRequest(BaseModel):
    """Batch evaluation suite request."""

    cases: list[EvalCase] = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class EvalCaseResult(BaseModel):
    """Per-case evaluation metrics."""

    query: str
    recall_at_k: float
    keyword_coverage: float
    faithfulness: float
    latency_ms: float


class EvalResponse(BaseModel):
    """Aggregated evaluation report across all test cases."""

    total_cases: int
    mean_recall_at_k: float
    mean_keyword_coverage: float
    mean_faithfulness: float
    p95_latency_ms: float
    results: list[EvalCaseResult]
