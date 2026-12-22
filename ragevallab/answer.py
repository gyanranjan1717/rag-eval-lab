"""Answer generation: Claude when a key is present, extractive otherwise."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import psycopg

from ragevallab import config
from ragevallab.embed import Embedder
from ragevallab.retrieve import Chunk, search

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "with", "should", "can",
}
WORD = re.compile(r"[a-z0-9_]+")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
ROLE = re.compile(r":[a-z]+:`([^`]+)`")


@dataclass(frozen=True)
class Citation:
    number: int
    url: str
    pep: int
    title: str
    section: str


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    method: str = "hybrid"
    latency_ms: float = 0.0
    generator: str = "extractive"
    top_similarity: float = 0.0


def should_refuse(results: list[Chunk], threshold: float = config.REFUSAL_THRESHOLD) -> bool:
    """Refuse when even the best retrieved chunk is too far from the question."""
    if not results:
        return True
    return max(result.similarity for result in results) < threshold


def _terms(text: str) -> set[str]:
    words = set()
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        words.add(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return words


def _clean(text: str) -> str:
    text = ROLE.sub(r"\1", text)
    text = text.replace("``", "").replace("::", ":")
    return re.sub(r"\s+", " ", text).strip()


def _looks_like_code(sentence: str) -> bool:
    hints = ("code-block", ">>>", "::", " = ", "def ", "class ", "import ", "return ", "print(")
    return any(hint in sentence for hint in hints)


def extractive_answer(question: str, results: list[Chunk], limit: int = 4) -> str:
    """Pick the sentences in the retrieved chunks that overlap most with the question."""
    wanted = _terms(question)
    chosen: list[str] = []
    seen: set[str] = set()

    def relevance(sentence: str) -> float:
        terms = _terms(sentence)
        return len(wanted & terms) / max(len(terms), 1) ** 0.5

    for number, chunk in enumerate(results[:3], start=1):
        body = chunk.content.split("\n\n", 1)[-1]
        sentences = [
            s
            for s in SENTENCE.split(_clean(body))
            if 40 <= len(s) <= 400 and not _looks_like_code(s)
        ]
        for sentence in sorted(sentences, key=relevance, reverse=True)[:2]:
            if sentence not in seen:
                seen.add(sentence)
                chosen.append(f"{sentence.rstrip('.')} [{number}].")
    if not chosen:
        return f"{_clean(results[0].content)[:400]} [1]"
    return " ".join(chosen[:limit])


def _claude_answer(question: str, results: list[Chunk]) -> str:
    from anthropic import Anthropic

    context = "\n\n".join(
        f"[{number}] PEP {chunk.pep}: {chunk.title} | {chunk.section} | {chunk.url}\n"
        f"{chunk.content}"
        for number, chunk in enumerate(results, start=1)
    )
    system = (
        "You answer questions about Python Enhancement Proposals using only the numbered "
        "sources given. Cite every claim with the source number in square brackets, like [1]. "
        "Never use outside knowledge and never cite a source that was not given. "
        'If the sources do not answer the question, reply exactly: not in the corpus'
    )
    client = Anthropic()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=600,
        temperature=0,
        system=system,
        messages=[
            {
                "role": "user",
                "content": f"Sources:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def ask(
    conn: psycopg.Connection,
    question: str,
    embedder: Embedder,
    method: str = "hybrid",
    k: int = config.DEFAULT_K,
    threshold: float = config.REFUSAL_THRESHOLD,
    use_llm: bool | None = None,
) -> Answer:
    started = time.perf_counter()
    results = search(conn, question, embedder, method=method, k=k)
    top_similarity = max((result.similarity for result in results), default=0.0)
    if should_refuse(results, threshold):
        return Answer(
            question=question,
            text="not in the corpus",
            refused=True,
            method=method,
            latency_ms=(time.perf_counter() - started) * 1000,
            top_similarity=top_similarity,
        )

    used = results[:4]
    citations = [
        Citation(number=i, url=c.url, pep=c.pep, title=c.title, section=c.section)
        for i, c in enumerate(used, start=1)
    ]
    llm = bool(os.environ.get("ANTHROPIC_API_KEY")) if use_llm is None else use_llm
    if llm:
        try:
            text = _claude_answer(question, used)
        except Exception as exc:  # network or quota problems should not break the CLI
            print(f"claude unavailable ({exc.__class__.__name__}), using extractive answer")
            text = extractive_answer(question, used)
            llm = False
    else:
        text = extractive_answer(question, used)

    return Answer(
        question=question,
        text=text,
        citations=citations,
        method=method,
        latency_ms=(time.perf_counter() - started) * 1000,
        generator="claude" if llm else "extractive",
        top_similarity=top_similarity,
    )


def format_answer(answer: Answer) -> str:
    if answer.refused:
        return answer.text
    lines = [answer.text, "", "Sources:"]
    for citation in answer.citations:
        section = f", section {citation.section}" if citation.section else ""
        lines.append(f"[{citation.number}] PEP {citation.pep} ({citation.title}{section})")
        lines.append(f"    {citation.url}")
    return "\n".join(lines)
