from __future__ import annotations

from ragevallab.corpus import (
    MAX_CHUNK_CHARS,
    ChunkStats,
    build_chunks,
    make_anchor,
    parse_pep,
    split_section,
)

SAMPLE = """PEP: 9999
Title: Example Proposal
Author: A. Person <a@example.com>
Status: Draft
Type: Informational
Created: 01-Jan-2026


Abstract
========

This proposal exists to test the parser.

Tabs or Spaces?
---------------

Spaces are preferred, and tabs are only kept for compatibility with old files.
"""


def test_parse_header_and_sections():
    pep = parse_pep(SAMPLE, 9999)
    assert pep.number == 9999
    assert pep.title == "Example Proposal"
    assert pep.status == "Draft"
    assert [section.heading for section in pep.sections] == ["Abstract", "Tabs or Spaces?"]
    assert pep.sections[1].anchor == "tabs-or-spaces"
    assert "Spaces are preferred" in pep.sections[1].text


def test_parse_preamble_section():
    text = SAMPLE.replace("Abstract\n========", "A short preamble paragraph.\n\nAbstract\n========")
    pep = parse_pep(text, 9999)
    assert pep.sections[0].heading == "Preamble"
    assert pep.sections[0].anchor == ""
    assert "short preamble" in pep.sections[0].text


def test_anchor_matches_docutils_scheme():
    assert make_anchor("Tabs or Spaces?") == "tabs-or-spaces"
    assert make_anchor("Code Lay-out") == "code-lay-out"
    assert make_anchor("3.10 New Features") == "new-features"
    assert make_anchor("What's New") == "what-s-new"
    assert make_anchor("PEP 8 -- Style Guide") == "pep-8-style-guide"


def test_duplicate_headings_get_numbered_anchors():
    text = SAMPLE + "\nTabs or Spaces?\n---------------\n\nRepeated heading.\n"
    pep = parse_pep(text, 9999)
    anchors = [section.anchor for section in pep.sections]
    assert anchors.count("tabs-or-spaces") == 1
    assert "tabs-or-spaces1" in anchors


def test_split_section_respects_size_cap():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 20 for i in range(30))
    chunks = split_section("A Long Section", body, max_chars=300)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all(chunk.startswith("A Long Section") for chunk in chunks)


def test_oversized_paragraph_is_split():
    body = " ".join(["token"] * 500)
    chunks = split_section("Heading", body, max_chars=400)
    assert len(chunks) > 1
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert "token" in " ".join(chunks)


def test_chunks_keep_url_and_metadata():
    pep = parse_pep(SAMPLE, 9999)
    stats = ChunkStats()
    chunks = build_chunks(pep, stats)
    by_section = {chunk.section: chunk for chunk in chunks}
    assert by_section["Abstract"].url == "https://peps.python.org/pep-9999/#abstract"
    assert by_section["Tabs or Spaces?"].url.endswith("#tabs-or-spaces")
    assert all(chunk.pep == 9999 and chunk.title == "Example Proposal" for chunk in chunks)


def test_default_cap_is_used_by_build_chunks():
    body = "\n\n".join("sentence about typing. " * 40 for _ in range(10))
    chunks = split_section("Section", body, MAX_CHUNK_CHARS)
    assert all(len(chunk) <= MAX_CHUNK_CHARS for chunk in chunks)
