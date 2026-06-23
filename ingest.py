"""Load a markdown/text knowledge base and split it into citeable chunks.

The corpus is split on markdown headings so every chunk carries the section
title it came from — that title becomes the citation shown to the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from config import settings, CORPUS_DIR


@dataclass
class Chunk:
    text: str
    source: str     # file name
    section: str    # nearest markdown heading
    chunk_id: str

    def to_dict(self) -> dict:
        return asdict(self)


_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.MULTILINE)


def _split_by_heading(md: str) -> list[tuple[str, str]]:
    """Return (section_title, body) pairs based on markdown headings."""
    sections: list[tuple[str, str]] = []
    matches = list(_HEADING.finditer(md))
    if not matches:
        return [("Document", md.strip())]
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        body = md[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start + size - 200:
                end = cut
        out.append(text[start:end].strip())
        start = end - overlap
    return [c for c in out if c]


def load_corpus(folder: Path = CORPUS_DIR) -> list[Chunk]:
    files = sorted(folder.glob("*.md")) + sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .md/.txt knowledge files in {folder}")
    chunks: list[Chunk] = []
    for path in files:
        md = path.read_text(encoding="utf-8")
        for section, body in _split_by_heading(md):
            for i, piece in enumerate(
                _window(body, settings.chunk_size, settings.chunk_overlap)
            ):
                chunks.append(
                    Chunk(
                        text=piece,
                        source=path.name,
                        section=section,
                        chunk_id=f"{path.name}::{section}::{i}",
                    )
                )
    return chunks
