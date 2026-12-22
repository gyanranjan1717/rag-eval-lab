"""FastAPI surface: POST /ask and GET /health."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragevallab import __version__, config, db
from ragevallab.answer import ask
from ragevallab.embed import Embedder
from ragevallab.retrieve import METHODS

app = FastAPI(title="rag-eval-lab", version=__version__)
embedder = Embedder()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    method: str = "hybrid"
    k: int = Field(default=config.DEFAULT_K, ge=1, le=20)


class CitationOut(BaseModel):
    number: int
    url: str
    pep: int
    title: str
    section: str


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    refused: bool
    method: str
    generator: str
    latency_ms: float
    top_similarity: float


@app.get("/health")
def health() -> dict:
    try:
        with db.connect() as conn:
            stats = db.corpus_stats(conn)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"database unavailable: {exc}") from exc
    return {"status": "ok", "embedding_model": config.EMBED_MODEL, **stats}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(request: AskRequest) -> AskResponse:
    if request.method not in METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"unknown method {request.method!r}; choose from {sorted(METHODS)}",
        )
    try:
        with db.connect() as conn:
            answer = ask(
                conn,
                request.question,
                embedder,
                method=request.method,
                k=request.k,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ask failed: {exc}") from exc
    payload = asdict(answer)
    payload["answer"] = payload.pop("text")
    return AskResponse(**payload)
