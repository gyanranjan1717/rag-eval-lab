from __future__ import annotations

import hashlib

from ragevallab.corpus import ChunkStats, ParsedPEP, Section, build_chunks


def make_pep(number: int, sections: list[Section]) -> ParsedPEP:
    return ParsedPEP(
        number=number,
        title=f"Proposal {number}",
        status="Final",
        sections=tuple(sections),
    )


def test_identical_chunks_are_deduplicated_across_documents():
    text = "This document has been placed in the public domain for everyone to use."
    stats = ChunkStats()
    build_chunks(make_pep(1, [Section("Copyright", "copyright", text)]), stats)
    build_chunks(make_pep(2, [Section("Copyright", "copyright", text)]), stats)
    assert len(stats.chunks) == 1
    assert stats.duplicates == 1
    assert stats.chunks[0].pep == 1


def test_different_content_is_kept():
    stats = ChunkStats()
    first = Section("Copyright", "copyright", "The first body text is long enough to keep.")
    second = Section("Copyright", "copyright", "The second body text is different and kept.")
    build_chunks(make_pep(1, [first]), stats)
    build_chunks(make_pep(2, [second]), stats)
    assert len(stats.chunks) == 2
    assert stats.duplicates == 0


def test_same_document_twice_is_fully_deduplicated():
    body = "A body long enough to keep in the corpus for the dedup check."
    pep = make_pep(1, [Section("Abstract", "abstract", body)])
    stats = ChunkStats()
    build_chunks(pep, stats)
    first = len(stats.chunks)
    build_chunks(pep, stats)
    assert len(stats.chunks) == first
    assert stats.duplicates == first


def test_chunk_id_is_sha256_of_content():
    stats = ChunkStats()
    chunks = build_chunks(
        make_pep(1, [Section("Abstract", "abstract", "Some body text that is long enough.")]), stats
    )
    expected = hashlib.sha256(chunks[0].content.encode("utf-8")).hexdigest()
    assert chunks[0].id == expected
    assert len(chunks[0].id) == 64


def test_long_sections_are_split_into_distinct_chunks():
    body = "\n\n".join(f"Paragraph {index} " + "word " * 30 for index in range(10))
    stats = ChunkStats()
    build_chunks(make_pep(1, [Section("Long", "long", body)]), stats)
    assert len(stats.chunks) > 1
    assert len({chunk.id for chunk in stats.chunks}) == len(stats.chunks)
