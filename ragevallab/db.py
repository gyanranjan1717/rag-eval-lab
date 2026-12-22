"""PostgreSQL + pgvector storage."""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from psycopg.rows import dict_row

from ragevallab import config
from ragevallab.corpus import ChunkRecord
from ragevallab.embed import Embedder

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    pep_number  INTEGER NOT NULL,
    title       TEXT NOT NULL,
    status      TEXT NOT NULL,
    section     TEXT NOT NULL,
    anchor      TEXT NOT NULL,
    url         TEXT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_pep_idx ON chunks (pep_number);
"""

INSERT = """
INSERT INTO chunks (id, pep_number, title, status, section, anchor, url, content, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO NOTHING
"""


def connect(dsn: str = config.DATABASE_URL) -> psycopg.Connection:
    conn = psycopg.connect(dsn, row_factory=dict_row)
    conn.execute("SET hnsw.ef_search = 100")
    return conn


def ensure_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA)
    conn.commit()


def existing_ids(conn: psycopg.Connection) -> set[str]:
    return {row["id"] for row in conn.execute("SELECT id FROM chunks")}


def insert_chunks(
    conn: psycopg.Connection,
    records: Sequence[ChunkRecord],
    vectors: Sequence[list[float]],
    batch_size: int = 100,
) -> int:
    rows = [
        (
            record.id,
            record.pep,
            record.title,
            record.status,
            record.section,
            record.anchor,
            record.url,
            record.content,
            Embedder.to_pgvector(vector),
        )
        for record, vector in zip(records, vectors, strict=True)
    ]
    with conn.cursor() as cur:
        for start in range(0, len(rows), batch_size):
            cur.executemany(INSERT, rows[start : start + batch_size])
    conn.commit()
    return len(rows)


def corpus_stats(conn: psycopg.Connection) -> dict[str, int]:
    row = conn.execute(
        "SELECT count(*) AS chunks, count(DISTINCT pep_number) AS peps, "
        "count(DISTINCT title) AS titles FROM chunks"
    ).fetchone()
    return {"chunks": row["chunks"], "peps": row["peps"], "titles": row["titles"]}


def reset(conn: psycopg.Connection) -> None:
    conn.execute("TRUNCATE chunks")
    conn.commit()
