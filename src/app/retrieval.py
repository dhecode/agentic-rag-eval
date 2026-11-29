"""Hybrid retrieval combining BM25 lexical scoring and dense vector cosine similarity via RRF."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from app.models import DocumentInput

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer."""
    return _TOKEN_RE.findall(text.lower())


def embed_text(text: str, dims: int = 64) -> list[float]:
    """Deterministic lightweight hashed-projection embedding for zero-dependency local runs."""
    vec = [0.0] * dims
    tokens = tokenize(text)
    if not tokens:
        return vec
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    return sum(x * y for x, y in zip(a, b, strict=False))


@dataclass
class IndexedDoc:
    """Internal representation of an indexed document."""

    doc: DocumentInput
    tokens: list[str]
    tf: Counter[str]
    vector: list[float]


class HybridRetriever:
    """In-memory hybrid retriever fusing BM25 and vector similarity with Reciprocal Rank Fusion."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self._k1 = k1
        self._b = b
        self._rrf_k = rrf_k
        self._docs: dict[str, IndexedDoc] = {}
        self._df: Counter[str] = Counter()
        self._avg_len: float = 0.0

    @property
    def count(self) -> int:
        return len(self._docs)

    def add_documents(self, documents: list[DocumentInput]) -> int:
        """Index or update a batch of documents and recompute corpus statistics."""
        for doc in documents:
            full_text = f"{doc.title}\n{doc.content}"
            tokens = tokenize(full_text)
            self._docs[doc.doc_id] = IndexedDoc(
                doc=doc,
                tokens=tokens,
                tf=Counter(tokens),
                vector=embed_text(full_text),
            )
        self._recompute_stats()
        return len(documents)

    def _recompute_stats(self) -> None:
        self._df.clear()
        total_len = 0
        for item in self._docs.values():
            total_len += len(item.tokens)
            for term in set(item.tokens):
                self._df[term] += 1
        self._avg_len = total_len / len(self._docs) if self._docs else 0.0

    def _bm25_score(self, query_tokens: list[str], item: IndexedDoc) -> float:
        if not self._docs or not item.tokens:
            return 0.0
        n_docs = len(self._docs)
        doc_len = len(item.tokens)
        score = 0.0
        for term in query_tokens:
            tf = item.tf.get(term, 0)
            if tf == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self._k1 * (1.0 - self._b + self._b * (doc_len / (self._avg_len or 1.0)))
            score += idf * ((tf * (self._k1 + 1.0)) / denom)
        return score

    def search(self, query: str, top_k: int = 3) -> list[tuple[DocumentInput, float]]:
        """Retrieve top_k documents ranked by Reciprocal Rank Fusion of BM25 + cosine scores."""
        if not self._docs:
            return []

        query_tokens = tokenize(query)
        query_vec = embed_text(query)

        bm25_ranked = sorted(
            self._docs.values(),
            key=lambda item: self._bm25_score(query_tokens, item),
            reverse=True,
        )
        vec_ranked = sorted(
            self._docs.values(),
            key=lambda item: cosine_similarity(query_vec, item.vector),
            reverse=True,
        )

        rrf_scores: dict[str, float] = {}
        for rank, item in enumerate(bm25_ranked, start=1):
            rrf_scores[item.doc.doc_id] = rrf_scores.get(item.doc.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
        for rank, item in enumerate(vec_ranked, start=1):
            rrf_scores[item.doc.doc_id] = rrf_scores.get(item.doc.doc_id, 0.0) + 1.0 / (self._rrf_k + rank)

        ordered_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:top_k]
        return [(self._docs[doc_id].doc, round(rrf_scores[doc_id], 6)) for doc_id in ordered_ids]
