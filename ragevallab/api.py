"""FastAPI surface: POST /ask and GET /health."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ragevallab import __version__, config, db
from ragevallab.answer import ask
from ragevallab.embed import Embedder
from ragevallab.retrieve import METHODS

app = FastAPI(title="rag-eval-lab", version=__version__)
embedder = Embedder()


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>RAG Eval Lab — PEP Explorer</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; color: #111; }
    .row { display: flex; gap: 0.5rem; margin: 1rem 0; }
    input[type="text"] { flex: 1; padding: 0.6rem; font-size: 1rem; }
    select, button { padding: 0.6rem 0.9rem; font-size: 1rem; cursor: pointer; }
    .card { background: #f7f7f9; border: 1px solid #e2e2e8; border-radius: 8px; padding: 1rem; margin-top: 1rem; }
    .meta { font-size: 0.85rem; color: #555; margin-bottom: 0.5rem; }
    .cite { margin: 0.35rem 0; }
  </style>
</head>
<body>
  <h1>RAG Eval Lab — Python PEPs</h1>
  <div class="row">
    <input id="q" type="text" placeholder="Ask about Python PEPs (e.g. How do I catch exception groups?)" />
    <select id="method">
      <option value="hybrid_weighted">hybrid_weighted</option>
      <option value="hybrid">hybrid</option>
      <option value="vector">vector</option>
      <option value="lexical">lexical</option>
      <option value="hybrid_fallback">hybrid_fallback</option>
    </select>
    <button onclick="ask()">Ask</button>
  </div>
  <div id="out"></div>
  <script>
    async function ask() {
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      const method = document.getElementById('method').value;
      const out = document.getElementById('out');
      out.innerHTML = '<div class="card">Searching...</div>';
      const res = await fetch('/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q, method, k: 6})
      });
      const data = await res.json();
      if (!res.ok) { out.innerHTML = `<div class="card">Error: ${data.detail}</div>`; return; }
      const cites = (data.citations || []).map(c =>
        `<div class="cite">[${c.number}] <a href="${c.url}" target="_blank">PEP ${c.pep}: ${c.title} — ${c.section}</a></div>`
      ).join('');
      out.innerHTML = `<div class="card">
        <div class="meta">Method: ${data.method} | Latency: ${data.latency_ms.toFixed(1)} ms | Top Cosine: ${data.top_similarity.toFixed(3)} | Refused: ${data.refused}</div>
        <p>${data.answer}</p>
        ${cites}
      </div>`;
    }
  </script>
</body>
</html>"""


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
