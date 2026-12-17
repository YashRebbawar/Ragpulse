"""Configurable, overlapping, sentence-aware chunking that preserves page numbers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from app.rag.documents import LoadedDocument

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z0-9\"'(\[#])|\n+")


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    page_number: int | None
    filename: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "filename": self.filename,
            "source": self.source,
            "metadata": self.metadata,
        }


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def _window_long_sentence(sentence: str, size: int, overlap: int) -> list[str]:
    step = max(1, size - overlap)
    return [sentence[i : i + size] for i in range(0, len(sentence), step) if sentence[i : i + size].strip()]


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Greedy sentence packing into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share roughly ``chunk_overlap`` characters of trailing
    sentences so that facts spanning a boundary remain retrievable.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    units: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) > chunk_size:
            units.extend(_window_long_sentence(sentence, chunk_size, chunk_overlap))
        else:
            units.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        added = len(unit) + (1 if current else 0)
        if current and length + added > chunk_size:
            chunks.append("\n".join(current))
            # carry trailing sentences as overlap
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                if carry_len + len(prev) + 1 > chunk_overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            current, length = carry, max(0, carry_len - 1)
            if current and length + len(unit) + 1 > chunk_size:
                current, length = [], 0
            added = len(unit) + (1 if current else 0)
        current.append(unit)
        length += added
    if current:
        chunks.append("\n".join(current))
    # drop exact duplicates while keeping order
    seen: set[str] = set()
    unique = []
    for c in chunks:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def make_chunk_id(document_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}:{index}:{text}".encode()).hexdigest()[:16]
    return f"{document_id}-c{index:04d}-{digest[:6]}"


def chunk_document(document: LoadedDocument, document_id: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in document.pages:
        for piece in chunk_text(page.text, chunk_size, chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, index, piece),
                    document_id=document_id,
                    text=piece,
                    chunk_index=index,
                    page_number=page.page_number,
                    filename=document.filename,
                    source=f"{document.filename}" + (f"#page={page.page_number}" if page.page_number else ""),
                    metadata={
                        **{k: v for k, v in document.metadata.items() if isinstance(v, str | int | float | bool)},
                        "document_type": document.document_type,
                    },
                )
            )
            index += 1
    return chunks
