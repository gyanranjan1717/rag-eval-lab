from __future__ import annotations

from ragevallab.answer import Answer, extractive_answer, format_answer, should_refuse
from ragevallab.retrieve import Chunk


def make_chunk(similarity: float, content: str = "Python uses spaces for indentation.") -> Chunk:
    return Chunk(
        id="x",
        pep=8,
        title="Style Guide for Python Code",
        status="Active",
        section="Tabs or Spaces?",
        anchor="tabs-or-spaces",
        url="https://peps.python.org/pep-0008/#tabs-or-spaces",
        content=content,
        score=1.0,
        similarity=similarity,
    )


def test_empty_results_are_refused():
    assert should_refuse([]) is True


def test_below_threshold_is_refused():
    assert should_refuse([make_chunk(0.20), make_chunk(0.30)], threshold=0.55) is True


def test_at_or_above_threshold_is_answered():
    assert should_refuse([make_chunk(0.55)], threshold=0.55) is False
    assert should_refuse([make_chunk(0.90)], threshold=0.55) is False


def test_best_result_decides_not_the_first():
    assert should_refuse([make_chunk(0.10), make_chunk(0.70)], threshold=0.55) is False


def test_refused_answer_prints_exact_phrase():
    answer = Answer(question="Who won the 2010 World Cup?", text="not in the corpus", refused=True)
    assert format_answer(answer) == "not in the corpus"


def test_extractive_answer_cites_sources():
    results = [
        make_chunk(0.8, "Python code should use four spaces per indentation level. Tabs should "
                        "only be used to remain consistent with code that is already indented "
                        "with tabs."),
        make_chunk(0.7, "Maximum line length is 79 characters for code and 72 for docstrings."),
    ]
    text = extractive_answer("How many spaces per indentation level?", results)
    assert "[1]" in text
    assert "four spaces" in text
