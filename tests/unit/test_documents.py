from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.chunking import chunk_document, chunk_text, split_sentences
from app.rag.documents import (
    DocumentExtractionError,
    DocumentValidationError,
    clean_text,
    load_document,
    resolve_safe_path,
)
from scripts.sample_docs import write_architecture_docx, write_minimal_pdf

EXT = [".pdf", ".txt", ".md", ".markdown", ".docx"]


def test_pdf_extraction_preserves_pages_and_metadata(tmp_path: Path) -> None:
    pdf = tmp_path / "guide.pdf"
    write_minimal_pdf(pdf, [["Page one says hello."], ["Page two mentions Trino."]], title="Guide Title")
    doc = load_document(pdf, EXT, 5)
    assert doc.document_type == "pdf"
    assert doc.page_count == 2
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "Trino" in doc.pages[1].text
    assert doc.metadata["title"] == "Guide Title"


def test_docx_extraction_includes_paragraphs_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "arch.docx"
    write_architecture_docx(path)
    doc = load_document(path, EXT, 5)
    assert doc.document_type == "docx"
    assert "Trino" in doc.full_text
    assert "Ingestion service | Data Platform" in doc.full_text
    assert doc.metadata["title"] == "Helios Data Platform Architecture"


def test_markdown_title_and_extra_metadata(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# My Heading\n\nSome   text\twith  spaces.\n")
    doc = load_document(path, EXT, 5, {"team": "core"})
    assert doc.metadata == {"title": "My Heading", "team": "core"}
    assert "Some text with spaces." in doc.full_text


def test_clean_text_normalises_whitespace_and_control_chars() -> None:
    raw = "Hello\x00   world\r\n\r\n\r\n\r\nNext-\nline \ufb01ne"
    assert clean_text(raw) == "Hello world\n\nNextline fine"


@pytest.mark.parametrize("name", ["../secret.txt", "/etc/passwd", "sub/../../x.md"])
def test_path_traversal_is_rejected(tmp_path: Path, name: str) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("top secret")
    with pytest.raises(DocumentValidationError):
        resolve_safe_path(name, [root])


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("x")
    (root / "link.md").symlink_to(outside)
    with pytest.raises(DocumentValidationError):
        resolve_safe_path("link.md", [root])


def test_relative_path_inside_root_is_resolved(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# A\n\ntext")
    assert resolve_safe_path("a.md", [root]) == (root / "a.md").resolve()


def test_validation_errors(tmp_path: Path) -> None:
    (tmp_path / "x.exe").write_bytes(b"MZ")
    with pytest.raises(DocumentValidationError, match="Unsupported"):
        load_document(tmp_path / "x.exe", EXT + [".exe"], 5)
    (tmp_path / "empty.txt").write_text("")
    with pytest.raises(DocumentValidationError, match="empty"):
        load_document(tmp_path / "empty.txt", EXT, 5)
    (tmp_path / "big.txt").write_text("a" * 2048)
    with pytest.raises(DocumentValidationError, match="maximum size"):
        load_document(tmp_path / "big.txt", EXT, 0.001)
    (tmp_path / "fake.pdf").write_text("not a pdf at all")
    with pytest.raises(DocumentValidationError, match="does not match"):
        load_document(tmp_path / "fake.pdf", EXT, 5)


def test_corrupt_pdf_raises_extraction_error(tmp_path: Path) -> None:
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4\ngarbage")
    with pytest.raises(DocumentExtractionError):
        load_document(tmp_path / "bad.pdf", EXT, 5)


# ----------------------------------------------------------------------------- chunking
def test_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share at least one sentence (overlap)
    shared = sum(1 for a, b in zip(chunks, chunks[1:], strict=False) if set(a.split("\n")) & set(b.split("\n")))
    assert shared >= len(chunks) - 2


def test_long_sentences_are_windowed() -> None:
    long_sentence = "".join(chr(97 + (i * 7) % 26) for i in range(1000))  # one 1000-char "word", no breaks
    chunks = chunk_text(long_sentence, chunk_size=300, chunk_overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) >= 4


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", 100, 100)


def test_split_sentences_handles_headings_and_lines() -> None:
    parts = split_sentences("# Title\nFirst sentence. Second one!\n- bullet item")
    assert parts == ["# Title", "First sentence.", "Second one!", "- bullet item"]


def test_chunk_document_preserves_identity(tmp_path: Path) -> None:
    pdf = tmp_path / "p.pdf"
    write_minimal_pdf(pdf, [["Alpha fact one.", "Alpha fact two."], ["Beta fact."]])
    doc = load_document(pdf, EXT, 5)
    chunks = chunk_document(doc, "DOC-1", 200, 20)
    assert [c.page_number for c in chunks] == [1, 2]
    assert chunks[1].source == "p.pdf#page=2"
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunk_document(doc, "DOC-1", 200, 20)[0].chunk_id == chunks[0].chunk_id  # deterministic
    payload = chunks[0].payload()
    assert payload["document_id"] == "DOC-1" and payload["filename"] == "p.pdf"
    assert payload["metadata"]["document_type"] == "pdf"
