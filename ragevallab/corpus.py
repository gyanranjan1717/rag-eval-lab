"""Download, parse and chunk the Python Enhancement Proposals."""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PEP_URL = "https://peps.python.org/pep-{number:04d}/"
TARBALL_URL = "https://codeload.github.com/python/peps/tar.gz/refs/heads/main"
PEP_MEMBER = re.compile(r"^[^/]+/peps/pep-\d{4}\.rst$")
HEADER_FIELD = re.compile(r"^([A-Za-z][A-Za-z0-9-]*):\s*(.*)$")
UNDERLINE = re.compile(r"^([=\-~^\"'`#*+_])\1{2,}$")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
MAX_CHUNK_CHARS = 1400
MIN_CHUNK_CHARS = 40


@dataclass(frozen=True)
class Section:
    heading: str
    anchor: str
    text: str


@dataclass(frozen=True)
class ParsedPEP:
    number: int
    title: str
    status: str
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    pep: int
    title: str
    status: str
    section: str
    anchor: str
    url: str
    content: str


@dataclass
class ChunkStats:
    chunks: list[ChunkRecord] = field(default_factory=list)
    duplicates: int = 0
    seen: set[str] = field(default_factory=set)


def make_anchor(text: str) -> str:
    """Reproduce the docutils id scheme used by the peps.python.org anchors."""
    value = unicodedata.normalize("NFKD", text.lower())
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9]+", "-", " ".join(value.split()))
    return re.sub(r"^[-0-9]+|-+$", "", value)


def _header(text: str) -> tuple[dict[str, str], int]:
    """Return the RFC-822 style header fields and the index of the first body line."""
    lines = text.splitlines()
    fields: dict[str, str] = {}
    key = ""
    end = 0
    for index, line in enumerate(lines):
        if not line.strip():
            end = index + 1
            break
        match = HEADER_FIELD.match(line)
        if match:
            key = match.group(1).lower()
            fields[key] = match.group(2).strip()
        elif key and line[:1].isspace():
            fields[key] = f"{fields[key]} {line.strip()}".strip()
        end = index + 1
    return fields, end


def _headings(lines: list[str], start: int) -> list[tuple[int, int, str]]:
    """Find RST section titles as (title index, body start index, title)."""
    found: list[tuple[int, int, str]] = []
    index = start
    while index < len(lines) - 1:
        title = lines[index]
        underline = lines[index + 1].rstrip()
        if title.strip() and not title[:1].isspace() and UNDERLINE.match(underline):
            width = len(underline.strip())
            if width >= len(title.strip()):
                found.append((index, index + 2, title.strip()))
                index += 2
                continue
        if (
            UNDERLINE.match(title.rstrip())
            and index + 2 < len(lines)
            and lines[index + 1].strip()
            and not lines[index + 1][:1].isspace()
            and lines[index + 2].rstrip().startswith(title.strip()[0])
            and UNDERLINE.match(lines[index + 2].rstrip())
        ):
            found.append((index + 1, index + 3, lines[index + 1].strip()))
            index += 3
            continue
        index += 1
    return found


def _has_prose(body: str) -> bool:
    """False for sections that contain only link targets, which the site drops."""
    return any(
        line.strip() and not line.strip().startswith("..") for line in body.splitlines()
    )


def parse_pep(text: str, number: int) -> ParsedPEP:
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    fields, body_start = _header(text)
    lines = text.splitlines()
    marks = _headings(lines, body_start)
    title = fields.get("title", f"PEP {number}").strip()
    status = fields.get("status", "Unknown").strip()

    sections: list[Section] = []
    used: dict[str, int] = {}
    preamble = "\n".join(lines[body_start : marks[0][0] if marks else len(lines)]).strip()
    if preamble:
        sections.append(Section(heading="Preamble", anchor="", text=preamble))

    for position, (_title_index, body_index, heading) in enumerate(marks):
        stop = marks[position + 1][0] if position + 1 < len(marks) else len(lines)
        body = "\n".join(lines[body_index:stop]).strip()
        if not body or not _has_prose(body):
            continue
        anchor = make_anchor(heading) or "section"
        if anchor in used:
            used[anchor] += 1
            anchor = f"{anchor}{used[anchor]}"
        else:
            used[anchor] = 0
        sections.append(Section(heading=heading, anchor=anchor, text=body))

    return ParsedPEP(number=number, title=title, status=status, sections=tuple(sections))


def _split_long(text: str, budget: int) -> list[str]:
    """Split one oversized paragraph into pieces of at most ``budget`` characters."""
    budget = max(budget, 200)
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE.split(text):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= budget:
            current = candidate
            continue
        if current:
            pieces.append(current)
        while len(sentence) > budget:
            cut = sentence.rfind(" ", 0, budget)
            cut = cut if cut > budget // 2 else budget
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        current = sentence
    if current:
        pieces.append(current)
    return pieces


def split_section(heading: str, body: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split a section body into self-contained chunks that repeat the heading."""
    body = body.strip()
    if not body:
        return []
    prefix = f"{heading}\n\n" if heading else ""
    budget = max(max_chars - len(prefix), 200)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if len(candidate) <= budget:
            buffer = candidate
            continue
        if buffer:
            chunks.append(prefix + buffer)
        if len(paragraph) <= budget:
            buffer = paragraph
        else:
            parts = _split_long(paragraph, budget)
            chunks.extend(prefix + part for part in parts[:-1])
            buffer = parts[-1] if parts else ""
    if buffer:
        chunks.append(prefix + buffer)
    return [chunk.strip() for chunk in chunks if len(chunk.strip()) >= MIN_CHUNK_CHARS]


def build_chunks(
    pep: ParsedPEP, stats: ChunkStats, max_chars: int = MAX_CHUNK_CHARS
) -> list[ChunkRecord]:
    """Turn a parsed PEP into deduplicated chunk records."""
    created: list[ChunkRecord] = []
    for section in pep.sections:
        for content in split_section(section.heading, section.text, max_chars):
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest in stats.seen:
                stats.duplicates += 1
                continue
            stats.seen.add(digest)
            url = PEP_URL.format(number=pep.number)
            if section.anchor:
                url = f"{url}#{section.anchor}"
            record = ChunkRecord(
                id=digest,
                pep=pep.number,
                title=pep.title,
                status=pep.status,
                section=section.heading,
                anchor=section.anchor,
                url=url,
                content=content,
            )
            stats.chunks.append(record)
            created.append(record)
    return created


def load_corpus(
    directory: Path, max_chars: int = MAX_CHUNK_CHARS
) -> tuple[list[ChunkRecord], ChunkStats]:
    """Parse every pep-NNNN.rst file in a directory."""
    stats = ChunkStats()
    for path in sorted(directory.glob("pep-*.rst")):
        match = re.search(r"pep-(\d+)\.rst$", path.name)
        if not match:
            continue
        parsed = parse_pep(path.read_text(encoding="utf-8", errors="replace"), int(match.group(1)))
        build_chunks(parsed, stats, max_chars)
    return stats.chunks, stats


def fetch_corpus(dest: Path, force: bool = False) -> int:
    """Download the python/peps tarball and extract pep-NNNN.rst files into ``dest``."""
    existing = sorted(dest.glob("pep-*.rst")) if dest.exists() else []
    if existing and not force:
        print(f"corpus already present: {len(existing)} PEP files in {dest}")
        return len(existing)

    print(f"downloading {TARBALL_URL}")
    request = urllib.request.Request(TARBALL_URL, headers={"User-Agent": "rag-eval-lab/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        blob = response.read()
    print(f"downloaded {len(blob) / 1_000_000:.1f} MB")

    dest.mkdir(parents=True, exist_ok=True)
    written = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not PEP_MEMBER.match(member.name):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            (dest / Path(member.name).name).write_bytes(handle.read())
            written += 1
    if written == 0:
        raise RuntimeError("no PEP files found in tarball")
    print(f"extracted {written} PEP files into {dest}")
    return written
