"""Paragraph-aware text chunking with configurable overlap.

The splitter packs whole paragraphs into chunks up to ``chunk_size``
characters. Paragraphs longer than the chunk size are hard-split on word
boundaries. Consecutive chunks share an overlapping tail so that context
is not lost at chunk borders.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    """A single chunk of a source document."""

    text: str
    index: int


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a paragraph longer than ``chunk_size`` on word boundaries."""
    pieces: list[str] = []
    start = 0
    while start < len(paragraph):
        end = min(len(paragraph), start + chunk_size)
        if end < len(paragraph):
            space = paragraph.rfind(" ", start, end)
            if space > start:
                end = space
        piece = paragraph[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(paragraph):
            break
        next_start = max(start + 1, end - overlap)
        # Snap the overlap start forward to a word boundary so chunks
        # never begin in the middle of a word.
        if next_start > 0 and paragraph[next_start - 1] != " ":
            space = paragraph.find(" ", next_start)
            next_start = end if space == -1 or space >= end else space + 1
        start = next_start
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Return the trailing ``overlap`` characters, snapped to a word start."""
    if overlap <= 0:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    space = tail.find(" ")
    if space != -1:
        tail = tail[space + 1 :]
    return tail.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars.

    Paragraph boundaries are preserved where possible. Returns an empty list
    for blank input.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    paragraphs = [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]
    if not paragraphs:
        return []

    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            pieces.extend(_split_long_paragraph(paragraph, chunk_size, overlap))
        else:
            pieces.append(paragraph)

    merged: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer}\n\n{piece}" if buffer else piece
        if len(candidate) > chunk_size and buffer:
            merged.append(buffer)
            tail = _overlap_tail(buffer, overlap)
            buffer = f"{tail}\n\n{piece}" if tail else piece
        else:
            buffer = candidate
    if buffer:
        merged.append(buffer)

    return [Chunk(text=chunk, index=i) for i, chunk in enumerate(merged)]
