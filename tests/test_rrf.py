from __future__ import annotations

import pytest

from ragevallab.retrieve import Chunk, reciprocal_rank_fusion


def make_chunk(chunk_id: str, similarity: float = 0.5) -> Chunk:
    return Chunk(
        id=chunk_id,
        pep=int(chunk_id[-1], 16) if chunk_id[-1] in "0123456789abcdef" else 1,
        title="Title",
        status="Final",
        section="Section",
        anchor="section",
        url=f"https://peps.python.org/pep-0001/#{chunk_id}",
        content=f"content {chunk_id}",
        score=0.0,
        similarity=similarity,
    )


def test_rrf_scores_and_order():
    first = [make_chunk("a"), make_chunk("b")]
    second = [make_chunk("b"), make_chunk("c")]
    fused = reciprocal_rank_fusion([first, second], k=60)
    assert [chunk.id for chunk in fused] == ["b", "a", "c"]
    scores = {chunk.id: chunk.score for chunk in fused}
    assert scores["b"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)


def test_rrf_k_parameter_changes_scores():
    lists = [[make_chunk("a"), make_chunk("b")]]
    fused = reciprocal_rank_fusion(lists, k=0)
    assert fused[0].score == pytest.approx(1.0)
    assert fused[1].score == pytest.approx(0.5)


def test_rrf_keeps_highest_similarity_for_refusal():
    first = [make_chunk("a", similarity=0.30)]
    second = [make_chunk("a", similarity=0.80), make_chunk("b", similarity=0.20)]
    fused = reciprocal_rank_fusion([first, second])
    assert fused[0].id == "a"
    assert fused[0].similarity == 0.80


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert [chunk.id for chunk in reciprocal_rank_fusion([[], [make_chunk("a")]])] == ["a"]


def test_rrf_is_deterministic_on_ties():
    first = [make_chunk("b"), make_chunk("a")]
    second = [make_chunk("a"), make_chunk("b")]
    fused = reciprocal_rank_fusion([first, second])
    assert [chunk.id for chunk in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(fused[1].score)


def test_weighted_rrf_favors_higher_weighted_list():
    dense = [make_chunk("dense_top"), make_chunk("shared")]
    sparse = [make_chunk("sparse_top"), make_chunk("shared")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60, weights=[0.75, 0.25])
    assert fused[0].id == "shared"
    assert fused[1].id == "dense_top"
    assert fused[2].id == "sparse_top"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([dense, sparse], weights=[1.0])
