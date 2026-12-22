# rag-eval-lab

A small, reproducible retrieval lab over the Python Enhancement Proposals (PEPs). It builds a
hybrid search index in PostgreSQL with pgvector and measures four retrieval methods on 50
hand-labelled questions.

The point is the evaluation, not the demo: every number below comes from `rag eval` on the corpus
and questions in this repository.

## Results

Real run on 5 November 2026: 745 PEPs, 17,933 chunks, 50 questions, top 5 retrieved per question.

| Method | Recall@1 | Recall@5 | MRR | Section recall@5 | p50 latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Lexical (ts_rank) | 0.360 | 0.500 | 0.417 | 0.280 | 4.1 |
| Vector (cosine, HNSW) | 0.700 | 0.940 | 0.801 | 0.560 | 4.5 |
| Hybrid (RRF, k=60) | 0.660 | 0.940 | 0.777 | 0.580 | 9.6 |
| Hybrid + lexical fallback | 0.660 | 0.940 | 0.777 | 0.580 | 8.3 |

The refusal check refused 5 of 5 out-of-corpus questions at a 0.68 cosine threshold.

Definitions: recall@k is the share of questions where a chunk from the gold PEP appears in the top
k. MRR is the mean reciprocal rank of the first gold-PEP chunk. Section recall@5 additionally
requires the gold section. Latency covers retrieval only (query embedding plus SQL), measured as
the median over 50 queries after one warm-up query per method.

## What I learned

1. Dense retrieval is the workhorse on this corpus. Vector search reaches 0.700 recall@1 and 0.940
   recall@5 against 0.360 and 0.500 for full-text search. Many questions use vocabulary that is not
   in the source text ("walrus operator", "t-string"), which is exactly where `ts_rank` fails.
2. Hybrid did not beat vector here: 0.660 recall@1 and 0.777 MRR against 0.700 and 0.801, with
   recall@5 tied at 0.940. Equal-weight RRF gives a weak lexical list the same vote as the strong
   vector list, so a bad lexical top hit can pull an unrelated chunk into the top five. With 50
   questions, a two-question gap is inside the noise band; the honest claim is that hybrid matches
   vector at k=5 but does not improve top-1 on this set.
3. Hybrid did place the exact gold section slightly more often (0.580 against 0.560), so fusion
   helps section-level precision even when it hurts document-level top-1.
4. The lexical fallback never fired. The vector search always returned rows, so hybrid and
   hybrid-fallback produced identical rankings, and their 1.3 ms latency difference is noise. The
   fallback is a resilience path for an empty vector result, not an accuracy feature.
5. Hybrid costs about twice the latency of vector search (9.6 ms against 4.5 ms p50) because it runs
   both queries. The absolute numbers are small; the ratio would matter at scale.
6. Fusion cuts both ways on keyword questions. Hybrid improved PEP 517 `build_wheel` from rank 4 to
   2 and `typing.Literal` from 5 to 3, but pushed `typing.TypeGuard` from 1 to 3. Tuning the weights
   or truncating the lexical candidate list is the obvious next experiment.
7. Refusal was separable on this corpus. The highest cosine similarity for the five out-of-corpus
   questions was 0.638 and the lowest in-corpus top-1 was 0.720, so 0.68 refused 5 of 5 without
   refusing a labelled question. The threshold was picked on these same questions, so this is a
   calibration result, not a held-out test. Five negatives is a small set.

## How it works

- **Corpus.** `scripts/fetch_corpus.py` downloads the `python/peps` tarball and extracts the
  `pep-NNNN.rst` files into `data/` (git-ignored, never committed).
- **Ingest.** Each PEP is parsed for number, title, status and sections. Sections are chunked to at
  most 1,400 characters, long paragraphs are split on sentence boundaries, and duplicate chunks are
  dropped by SHA-256 of the content. Every chunk keeps a
  `https://peps.python.org/pep-XXXX/#section-anchor` URL built with the same id scheme as the
  published site.
- **Storage.** PostgreSQL 16 with pgvector (`pgvector/pgvector:pg16`, host port 55433). The
  `chunks` table has a `vector(384)` embedding, an HNSW index with cosine distance, a generated
  `tsvector` column and a GIN index on it.
- **Embeddings.** Local and free: `fastembed` with `BAAI/bge-small-en-v1.5` (384 dimensions),
  embedded in batches of 256 chunks.
- **Retrieval.** Four functions with the same signature: lexical (`ts_rank` over
  `websearch_to_tsquery`), vector (cosine over HNSW), hybrid (reciprocal rank fusion, k=60) and
  hybrid with a lexical fallback when the vector search returns nothing.
- **Answering.** `rag ask` retrieves the top chunks and returns an extractive answer built from the
  best-matching sentences with numbered citations. If `ANTHROPIC_API_KEY` is set it asks Claude
  (`claude-haiku-4-5-20251001`) to answer from the same numbered sources only. If the best cosine
  similarity is below the threshold it prints `not in the corpus`. The Claude path is implemented
  but none of the numbers above use it: every reported run used the extractive generator.
- **Evaluation.** `rag eval` reports recall@1, recall@5, MRR and p50 latency per method, plus the
  refusal check, in `reports/retrieval.md` and `reports/retrieval.json`.

## Reproduce

Requirements: Docker, `uv`, and about 2 GB of disk for the corpus, model and database volume.

```bash
make up       # start PostgreSQL 16 + pgvector on localhost:55433
make setup    # uv sync --extra dev
make corpus   # download the PEP sources into data/
make ingest   # parse, chunk, embed and store (about 10 minutes on an M-series Mac)
make eval     # write reports/retrieval.md and reports/retrieval.json
```

Ask a question or start the API:

```bash
make ask Q="What is the maximum line length in PEP 8?"
make api      # uvicorn on http://localhost:8000
curl -s localhost:8000/health
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I catch exception groups?", "method": "hybrid", "k": 6}'
```

Ingest is idempotent: it skips chunk hashes already in the table. Use `rag ingest --reset` to
rebuild from scratch. Unit tests and lint do not need Docker:

```bash
make test
make lint
```

## API

- `GET /health` returns the corpus counts and the embedding model, or 503 if the database is down.
- `POST /ask` takes `{"question": "...", "method": "hybrid", "k": 6}` and returns the answer,
  numbered citations with URLs, the refusal flag, the generator (`extractive` or `claude`) and the
  latency.

## Corpus and licence

The corpus is the Python Enhancement Proposals from <https://github.com/python/peps>, published at
<https://peps.python.org/>. The PEP repository is public domain / CC0; the sources are downloaded
at runtime and never committed here. Credit for the texts goes to the PEP authors and the Python
community.

The code in this repository is MIT licensed. Copyright (c) 2026 Vanshaj Kakkar.
