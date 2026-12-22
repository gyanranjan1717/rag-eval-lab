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


def reciprocal_rank_fusion(ranked_lists: list[list[Chunk]], k: int = config.RRF_K) -> list[Chunk]:
    """Fuse ranked lists with RRF: score = sum(1 / (k + rank)), rank starts at 1."""
    scores: dict[str, float] = {}
    best: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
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


METHODS = {
    "lexical": lexical,
    "vector": vector,
    "hybrid": hybrid,
    "hybrid_fallback": hybrid_fallback,
}

LABELS = {
    "lexical": "Lexical (ts_rank)",
    "vector": "Vector (cosine, HNSW)",
    "hybrid": "Hybrid (RRF, k=60)",
    "hybrid_fallback": "Hybrid + lexical fallback",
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
