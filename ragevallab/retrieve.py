"""The four retrieval methods, all behind one signature."""

from __future__ import annotations

from dataclasses import dataclass, replace

import psycopg

from ragevallab import config
from ragevallab.embed import Embedder

COLUMNS = "id, pep_number, title, status, section, anchor, url, content"


@dataclass(frozen=True)
class Chunk:
    id: str
    pep: int
    title: str
    status: str
    section: str
    anchor: str
    url: str
    content: str
    score: float
    similarity: float


LEXICAL_SQL = f"""
WITH q AS (SELECT websearch_to_tsquery('english', %s) AS tsq)
SELECT {COLUMNS},
       ts_rank(tsv, q.tsq) AS score,
       1 - (embedding <=> %s::vector) AS similarity
FROM chunks, q
WHERE tsv @@ q.tsq
ORDER BY score DESC
LIMIT %s
"""

VECTOR_SQL = f"""
SELECT {COLUMNS},
       1 - (embedding <=> %s::vector) AS similarity,
       1 - (embedding <=> %s::vector) AS score
FROM chunks
ORDER BY embedding <=> %s::vector
LIMIT %s
"""


def _rows(rows) -> list[Chunk]:
    return [
        Chunk(
            id=row["id"],
            pep=row["pep_number"],
            title=row["title"],
            status=row["status"],
            section=row["section"],
            anchor=row["anchor"],
            url=row["url"],
            content=row["content"],
            score=float(row["score"]),
            similarity=float(row["similarity"]),
        )
        for row in rows
    ]


def lexical(conn: psycopg.Connection, query: str, embedder: Embedder, k: int = 10) -> list[Chunk]:
    vector = Embedder.to_pgvector(embedder.embed_query(query))
    rows = conn.execute(LEXICAL_SQL, (query, vector, k)).fetchall()
    return _rows(rows)


def vector(conn: psycopg.Connection, query: str, embedder: Embedder, k: int = 10) -> list[Chunk]:
    vector = Embedder.to_pgvector(embedder.embed_query(query))
    rows = conn.execute(VECTOR_SQL, (vector, vector, vector, k)).fetchall()
    return _rows(rows)


def reciprocal_rank_fusion(
    ranked_lists: list[list[Chunk]],
    k: int = config.RRF_K,
    weights: list[float] | None = None,
) -> list[Chunk]:
    """Fuse ranked lists with weighted RRF: score = sum(w / (k + rank)), rank starts at 1."""
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")
    resolved_weights = weights if weights is not None else [1.0] * len(ranked_lists)

    scores: dict[str, float] = {}
    best: dict[str, Chunk] = {}
    for weight, ranked in zip(resolved_weights, ranked_lists):
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + weight / (k + rank)
            if chunk.id not in best or chunk.similarity > best[chunk.id].similarity:
                best[chunk.id] = chunk
    ordered = sorted(best.values(), key=lambda chunk: (-scores[chunk.id], chunk.id))
    return [replace(chunk, score=scores[chunk.id]) for chunk in ordered]


def _candidate_depth(k: int) -> int:
    return max(k * 4, 50)


def hybrid(conn: psycopg.Connection, query: str, embedder: Embedder, k: int = 10) -> list[Chunk]:
    depth = _candidate_depth(k)
    lists = [
        vector(conn, query, embedder, depth),
        lexical(conn, query, embedder, depth),
    ]
    return reciprocal_rank_fusion(lists, k=config.RRF_K)[:k]


def hybrid_fallback(
    conn: psycopg.Connection, query: str, embedder: Embedder, k: int = 10
) -> list[Chunk]:
    """Hybrid retrieval that degrades to lexical search when the vector search is empty."""
    depth = _candidate_depth(k)
    dense = vector(conn, query, embedder, depth)
    if not dense:
        return lexical(conn, query, embedder, k)
    sparse = lexical(conn, query, embedder, depth)
    return reciprocal_rank_fusion([dense, sparse], k=config.RRF_K)[:k]


def hybrid_weighted(
    conn: psycopg.Connection, query: str, embedder: Embedder, k: int = 10
) -> list[Chunk]:
    """Weighted RRF favoring dense vector retrieval (0.75) over lexical search (0.25)."""
    depth = _candidate_depth(k)
    dense = vector(conn, query, embedder, depth)
    sparse = lexical(conn, query, embedder, depth)
    return reciprocal_rank_fusion([dense, sparse], k=config.RRF_K, weights=[0.75, 0.25])[:k]


METHODS = {
    "lexical": lexical,
    "vector": vector,
    "hybrid": hybrid,
    "hybrid_fallback": hybrid_fallback,
    "hybrid_weighted": hybrid_weighted,
}

LABELS = {
    "lexical": "Lexical (ts_rank)",
    "vector": "Vector (cosine, HNSW)",
    "hybrid": "Hybrid (RRF, k=60)",
    "hybrid_fallback": "Hybrid + lexical fallback",
    "hybrid_weighted": "Hybrid weighted (0.75 vector / 0.25 lexical)",
}


def search(
    conn: psycopg.Connection,
    query: str,
    embedder: Embedder,
    method: str = "hybrid",
    k: int = config.DEFAULT_K,
) -> list[Chunk]:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    return METHODS[method](conn, query, embedder, k)
