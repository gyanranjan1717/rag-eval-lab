"""`rag` command line interface: ingest, ask, eval."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from ragevallab import config, db
from ragevallab.answer import ask, format_answer
from ragevallab.corpus import fetch_corpus, load_corpus
from ragevallab.embed import Embedder
from ragevallab.evaluate import (
    evaluate,
    load_questions,
    load_refusals,
    print_summary,
    write_reports,
)
from ragevallab.retrieve import METHODS


def cmd_ingest(args: argparse.Namespace) -> int:
    if not any(config.DATA_DIR.glob("pep-*.rst")):
        fetch_corpus(config.DATA_DIR)

    files = len(list(config.DATA_DIR.glob("pep-*.rst")))
    chunks, stats = load_corpus(config.DATA_DIR, args.max_chars)
    if args.limit:
        chunks = chunks[: args.limit]
    print(
        f"parsed {files} PEP files into {len(chunks)} chunks "
        f"({stats.duplicates} duplicate chunks removed by content hash)"
    )

    conn = db.connect(args.database_url)
    db.ensure_schema(conn)
    if args.reset:
        db.reset(conn)
        print("cleared existing chunks")
    known = db.existing_ids(conn)
    new = [chunk for chunk in chunks if chunk.id not in known]
    print(f"{len(new)} chunks to embed, {len(chunks) - len(new)} already stored")

    embedder = Embedder()
    batch = args.batch
    for start in range(0, len(new), batch):
        window = new[start : start + batch]
        vectors = list(
            embedder.embed_documents(
                [chunk.content for chunk in window], batch_size=config.EMBED_BATCH
            )
        )
        db.insert_chunks(conn, window, vectors)
        print(f"embedded {start + len(window)}/{len(new)}", flush=True)

    print("corpus:", db.corpus_stats(conn))
    conn.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    conn = db.connect(args.database_url)
    answer = ask(
        conn,
        args.question,
        Embedder(),
        method=args.method,
        k=args.k,
        threshold=args.threshold,
        use_llm=False if args.no_llm else None,
    )
    conn.close()
    if args.json:
        print(json.dumps(asdict(answer), indent=2))
    else:
        print(format_answer(answer))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    questions = load_questions(Path(args.questions))
    refusals = load_refusals(Path(args.refusals))
    conn = db.connect(args.database_url)
    payload = evaluate(
        conn,
        Embedder(),
        questions,
        refusals,
        k=args.k,
        threshold=args.threshold,
    )
    conn.close()
    paths = write_reports(payload, Path(args.reports_dir))
    print_summary(payload, paths)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    parser.add_argument("--database-url", default=config.DATABASE_URL)
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="parse, chunk, embed and store the PEPs")
    ingest.add_argument("--reset", action="store_true", help="truncate the chunks table first")
    ingest.add_argument("--limit", type=int, help="only ingest the first N chunks")
    ingest.add_argument("--batch", type=int, default=256, help="chunks per embedding batch")
    ingest.add_argument("--max-chars", type=int, default=config.MAX_CHUNK_CHARS)
    ingest.set_defaults(func=cmd_ingest)

    ask_cmd = sub.add_parser("ask", help="answer a question with numbered citations")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--method", choices=sorted(METHODS), default="hybrid")
    ask_cmd.add_argument("-k", type=int, default=config.DEFAULT_K)
    ask_cmd.add_argument("--threshold", type=float, default=config.REFUSAL_THRESHOLD)
    ask_cmd.add_argument("--no-llm", action="store_true", help="force the extractive answer")
    ask_cmd.add_argument("--json", action="store_true")
    ask_cmd.set_defaults(func=cmd_ask)

    eval_cmd = sub.add_parser("eval", help="run the labelled retrieval evaluation")
    eval_cmd.add_argument("--questions", default="eval/questions.jsonl")
    eval_cmd.add_argument("--refusals", default="eval/refusals.jsonl")
    eval_cmd.add_argument("-k", type=int, default=5)
    eval_cmd.add_argument("--threshold", type=float, default=config.REFUSAL_THRESHOLD)
    eval_cmd.add_argument("--reports-dir", default=str(config.REPORTS_DIR))
    eval_cmd.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
