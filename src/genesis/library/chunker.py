"""Deterministic, boundary-aware text chunking for ingested book sections."""

from __future__ import annotations

import re
from dataclasses import dataclass

from genesis.library.reader import BookSection

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    section_index: int
    chapter_title: str
    page_number: int | None
    text: str
    char_count: int


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    """Split an oversized unit on whitespace, or hard-slice if a single token exceeds max_chars."""
    words = text.split(" ")
    parts: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for w in words:
        if len(w) > max_chars:
            if cur:
                parts.append(" ".join(cur))
                cur.clear()
                cur_len = 0
            for i in range(0, len(w), max_chars):
                parts.append(w[i : i + max_chars])
            continue
        add_len = len(w) if not cur else len(w) + 1
        if cur_len + add_len > max_chars and cur:
            parts.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add_len

    if cur:
        parts.append(" ".join(cur))
    return parts


def chunk_section(
    section: BookSection,
    *,
    start_chunk_index: int = 0,
    max_chars: int = 800,
) -> list[TextChunk]:
    """Deterministically split a BookSection into chunks preferring paragraph/sentence boundaries."""
    if max_chars < 64:
        raise ValueError("max_chars must be >= 64")

    raw_text = section.text.strip()
    if not raw_text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if len(sent) <= max_chars:
                    units.append(sent)
                else:
                    units.extend(_split_long_unit(sent, max_chars))

    chunks: list[TextChunk] = []
    buf: list[str] = []
    buf_len = 0
    idx = start_chunk_index

    for unit in units:
        sep_len = 2 if buf else 0
        if buf_len + sep_len + len(unit) > max_chars and buf:
            joined = "\n\n".join(buf)
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    section_index=section.section_index,
                    chapter_title=section.title,
                    page_number=section.page_number,
                    text=joined,
                    char_count=len(joined),
                )
            )
            idx += 1
            buf = [unit]
            buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += sep_len + len(unit)

    if buf:
        joined = "\n\n".join(buf)
        chunks.append(
            TextChunk(
                chunk_index=idx,
                section_index=section.section_index,
                chapter_title=section.title,
                page_number=section.page_number,
                text=joined,
                char_count=len(joined),
            )
        )

    return chunks
