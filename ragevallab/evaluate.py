"""Evaluation harness: recall@k, MRR, latency and the refusal check."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from ragevallab import config
from ragevallab.answer import ask
from ragevallab.embed import Embedder
from ragevallab.retrieve import LABELS, METHODS, Chunk, search


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    pep: int
    section: str | None = None
    kind: str = "paraphrase"


@dataclass(frozen=True)
class RefusalQuestion:
    id: str
    question: str


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(
            Question(
                id=row["id"],
                question=row["question"],
                pep=int(row["pep"]),
                section=row.get("section"),
                kind=row.get("kind", "paraphrase"),
            )
        )
    return questions


def load_refusals(path: Path) -> list[RefusalQuestion]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(RefusalQuestion(id=row["id"], question=row["question"]))
    return questions


def first_hit(results: list[Chunk], pep: int) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if chunk.pep == pep:
            return rank
    return None


def first_section_hit(results: list[Chunk], pep: int, section: str | None) -> int | None:
    if not section:
        return None
    for rank, chunk in enumerate(results, start=1):
        if chunk.pep == pep and chunk.section == section:
            return rank
    return None


def run_method(
    conn: psycopg.Connection,
    embedder: Embedder,
    questions: list[Question],
    method: str,
    k: int = 5,
) -> dict:
    search(conn, questions[0].question, embedder, method, k)  # warm up model and plans
    rows = []
    latencies = []
    for question in questions:
        started = time.perf_counter()
        results = search(conn, question.question, embedder, method, k)
        elapsed = (time.perf_counter() - started) * 1000
        latencies.append(elapsed)
        rows.append(
            {
                "id": question.id,
                "question": question.question,
                "pep": question.pep,
                "rank": first_hit(results, question.pep),
                "section_rank": first_section_hit(results, question.pep, question.section),
                "top_peps": [chunk.pep for chunk in results],
                "latency_ms": round(elapsed, 2),
            }
        )

    total = len(rows)
    recall_1 = sum(1 for row in rows if row["rank"] == 1) / total
    recall_5 = sum(1 for row in rows if row["rank"] and row["rank"] <= k) / total
    mrr = sum(1.0 / row["rank"] for row in rows if row["rank"]) / total
    section_5 = sum(
        1 for row in rows if row["section_rank"] and row["section_rank"] <= k
    ) / total
    return {
        "method": method,
        "label": LABELS[method],
        "recall_at_1": round(recall_1, 4),
        "recall_at_5": round(recall_5, 4),
        "mrr": round(mrr, 4),
        "section_recall_at_5": round(section_5, 4),
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(sorted(latencies)[int(0.95 * (total - 1))], 2),
        "per_question": rows,
    }


def run_refusals(
    conn: psycopg.Connection,
    embedder: Embedder,
    questions: list[RefusalQuestion],
    threshold: float,
) -> dict:
    rows = []
    for question in questions:
        answer = ask(
            conn,
            question.question,
            embedder,
            method="hybrid",
            threshold=threshold,
            use_llm=False,
        )
        rows.append(
            {
                "id": question.id,
                "question": question.question,
                "refused": answer.refused,
                "top_similarity": round(answer.top_similarity, 4),
                "answer": answer.text,
            }
        )
    refused = sum(1 for row in rows if row["refused"])
    return {"refused": refused, "total": len(rows), "threshold": threshold, "questions": rows}


def evaluate(
    conn: psycopg.Connection,
    embedder: Embedder,
    questions: list[Question],
    refusals: list[RefusalQuestion],
    k: int = 5,
    threshold: float = config.REFUSAL_THRESHOLD,
) -> dict:
    from ragevallab.db import corpus_stats

    summary = {}
    for method in METHODS:
        print(f"evaluating {method} ...", flush=True)
        summary[method] = run_method(conn, embedder, questions, method, k)

    print("running refusal check ...", flush=True)
    refusal = run_refusals(conn, embedder, refusals, threshold)
    kinds = {}
    for question in questions:
        kinds[question.kind] = kinds.get(question.kind, 0) + 1

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "embedding_model": config.EMBED_MODEL,
            "embedding_dim": config.EMBED_DIM,
            "rrf_k": config.RRF_K,
            "eval_k": k,
            "refusal_threshold": threshold,
            "chunk_max_chars": config.MAX_CHUNK_CHARS,
            "hnsw_ef_search": 100,
        },
        "corpus": corpus_stats(conn),
        "questions": {"total": len(questions), "by_kind": kinds},
        "summary": summary,
        "refusals": refusal,
    }


def render_markdown(payload: dict) -> str:
    config = payload["config"]
    corpus = payload["corpus"]
    summary = payload["summary"]
    refusal = payload["refusals"]
    kinds = ", ".join(f"{count} {kind}" for kind, count in payload["questions"]["by_kind"].items())
    lines = [
        "# Retrieval evaluation",
        "",
        f"Run: {payload['generated_at']}",
        "",
        (
            f"Corpus: {corpus['peps']} PEPs, {corpus['chunks']} chunks after deduplication. "
            f"Embedding: `{config['embedding_model']}` ({config['embedding_dim']} dimensions), "
            "cosine distance, HNSW index."
        ),
        (
            f"Questions: {payload['questions']['total']} ({kinds}). "
            f"Evaluation depth: top {config['eval_k']}. RRF constant: {config['rrf_k']}. "
            f"Refusal threshold: {config['refusal_threshold']} best cosine similarity."
        ),
        "",
        "## Results",
        "",
        "| Method | Recall@1 | Recall@5 | MRR | Section recall@5 | p50 latency (ms) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for method in METHODS:
        row = summary[method]
        lines.append(
            f"| {row['label']} | {row['recall_at_1']:.3f} | {row['recall_at_5']:.3f} | "
            f"{row['mrr']:.3f} | {row['section_recall_at_5']:.3f} | "
            f"{row['p50_latency_ms']:.1f} |"
        )
    lines += [
        "",
        "Latency is retrieval only: query embedding plus SQL, median over the question set, "
        "measured after one warm-up query per method.",
        "",
        "## Refusal check",
        "",
        f"{refusal['refused']} of {refusal['total']} out-of-corpus questions refused "
        f"at threshold {refusal['threshold']}.",
        "",
        "| Question | Best cosine | Refused |",
        "| --- | --- | --- |",
    ]
    for row in refusal["questions"]:
        lines.append(
            f"| {row['question']} | {row['top_similarity']:.3f} | "
            f"{'yes' if row['refused'] else 'no'} |"
        )

    lines += [
        "",
        "## Per-question rank of the gold PEP",
        "",
        "| ID | Gold PEP | Question | Lexical | Vector | Hybrid | Hybrid + fallback |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_id = {row["id"]: row for row in summary["lexical"]["per_question"]}
    for question_id, lexical_row in by_id.items():
        ranks = []
        for method in METHODS:
            row = next(r for r in summary[method]["per_question"] if r["id"] == question_id)
            ranks.append("miss" if row["rank"] is None else str(row["rank"]))
        question = lexical_row["question"].replace("|", "\\|")
        lines.append(
            f"| {question_id} | {lexical_row['pep']} | {question} | "
            + " | ".join(ranks)
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def write_reports(payload: dict, reports_dir: Path = config.REPORTS_DIR) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    markdown = reports_dir / "retrieval.md"
    json_path = reports_dir / "retrieval.json"
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return markdown, json_path


def print_summary(payload: dict, paths: tuple[Path, Path] | None = None) -> None:
    print()
    print(f"{'method':<24} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'p50 ms':>8}")
    for method in METHODS:
        row = payload["summary"][method]
        print(
            f"{method:<24} {row['recall_at_1']:>6.3f} {row['recall_at_5']:>6.3f} "
            f"{row['mrr']:>6.3f} {row['p50_latency_ms']:>8.1f}"
        )
    refusal = payload["refusals"]
    print(f"refusals: {refusal['refused']}/{refusal['total']} refused")
    if paths:
        print(f"wrote {paths[0]} and {paths[1]}")


__all__ = [
    "Question",
    "RefusalQuestion",
    "evaluate",
    "load_questions",
    "load_refusals",
    "print_summary",
    "render_markdown",
    "run_method",
    "run_refusals",
    "write_reports",
]
