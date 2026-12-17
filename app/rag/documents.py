"""Safe document loading: validation, text extraction, cleaning and metadata.

Supported formats: PDF, DOCX, TXT and Markdown. Paths are resolved and must lie
inside an allow-listed root directory, which blocks path traversal and access to
arbitrary files on the host.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.observability.logging import get_logger

logger = get_logger(__name__)

TYPE_BY_EXTENSION = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
}
_MAGIC = {"pdf": b"%PDF", "docx": b"PK\x03\x04"}


class DocumentValidationError(ValueError):
    """Raised when a document is rejected before processing (never retried)."""


class DocumentExtractionError(RuntimeError):
    """Raised when a valid-looking document cannot be parsed."""


@dataclass(slots=True)
class PageText:
    text: str
    page_number: int | None  # 1-based for paginated formats, None otherwise


@dataclass(slots=True)
class LoadedDocument:
    path: Path
    filename: str
    document_type: str
    content_hash: str
    size_bytes: int
    pages: list[PageText]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_count(self) -> int | None:
        return len(self.pages) if self.document_type == "pdf" else None

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


def resolve_safe_path(candidate: str | Path, allowed_roots: list[Path]) -> Path:
    """Resolve ``candidate`` and ensure it is a regular file inside an allowed root.

    Relative paths are interpreted relative to the first allowed root. Symlinks are
    resolved before the containment check so they cannot escape the roots.
    """
    raw = str(candidate)
    if not raw or "\x00" in raw:
        raise DocumentValidationError("Invalid document path")
    roots = [r.resolve() for r in allowed_roots]
    path = Path(raw)
    if not path.is_absolute():
        path = roots[0] / path
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root) for root in roots):
        raise DocumentValidationError("Document path is outside the allowed document directories")
    if not resolved.exists():
        raise DocumentValidationError(f"Document not found: {resolved.name}")
    if not resolved.is_file():
        raise DocumentValidationError("Document path is not a regular file")
    return resolved


def validate_file(path: Path, allowed_extensions: list[str], max_size_mb: float) -> str:
    extension = path.suffix.lower()
    if extension not in allowed_extensions or extension not in TYPE_BY_EXTENSION:
        raise DocumentValidationError(f"Unsupported file type '{extension}'")
    size = path.stat().st_size
    if size == 0:
        raise DocumentValidationError("Document is empty")
    if size > max_size_mb * 1024 * 1024:
        raise DocumentValidationError(f"Document exceeds maximum size of {max_size_mb} MB")
    doc_type = TYPE_BY_EXTENSION[extension]
    magic = _MAGIC.get(doc_type)
    if magic is not None:
        with path.open("rb") as fh:
            if not fh.read(len(magic)) == magic:
                raise DocumentValidationError(f"File content does not match the '{extension}' format")
    return doc_type


_WS = re.compile(r"[ \t\f\v]+")
_MANY_NL = re.compile(r"\n{3,}")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Normalise unicode, strip control characters and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NL.sub("\n\n", text).strip()


def _extract_pdf(path: Path) -> tuple[list[PageText], dict[str, Any]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise DocumentExtractionError("Encrypted PDFs are not supported")
        pages = [PageText(clean_text(page.extract_text() or ""), i + 1) for i, page in enumerate(reader.pages)]
        info = reader.metadata or {}
        meta = {
            "title": str(info.get("/Title")) if info.get("/Title") else None,
            "author": str(info.get("/Author")) if info.get("/Author") else None,
        }
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to parse PDF: {exc}") from exc
    return pages, {k: v for k, v in meta.items() if v}


def _extract_docx(path: Path) -> tuple[list[PageText], dict[str, Any]]:
    import docx

    try:
        document = docx.Document(str(path))
        parts: list[str] = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        props = document.core_properties
        meta = {"title": props.title or None, "author": props.author or None}
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to parse DOCX: {exc}") from exc
    return [PageText(clean_text("\n".join(parts)), None)], {k: v for k, v in meta.items() if v}


def _extract_text(path: Path, doc_type: str) -> tuple[list[PageText], dict[str, Any]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    meta: dict[str, Any] = {}
    if doc_type == "markdown":
        heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        if heading:
            meta["title"] = heading.group(1).strip()
    return [PageText(clean_text(text), None)], meta


def load_document(
    path: Path,
    allowed_extensions: list[str],
    max_size_mb: float,
    extra_metadata: dict[str, Any] | None = None,
) -> LoadedDocument:
    """Validate and extract a document already resolved with :func:`resolve_safe_path`."""
    doc_type = validate_file(path, allowed_extensions, max_size_mb)
    data = path.read_bytes()
    content_hash = hashlib.sha256(data).hexdigest()
    if doc_type == "pdf":
        pages, meta = _extract_pdf(path)
    elif doc_type == "docx":
        pages, meta = _extract_docx(path)
    else:
        pages, meta = _extract_text(path, doc_type)
    if not any(p.text.strip() for p in pages):
        raise DocumentExtractionError("No extractable text found in document")
    metadata = {**meta, **(extra_metadata or {})}
    metadata.setdefault("title", path.stem.replace("_", " ").replace("-", " ").title())
    return LoadedDocument(
        path=path,
        filename=path.name,
        document_type=doc_type,
        content_hash=content_hash,
        size_bytes=len(data),
        pages=pages,
        metadata=metadata,
    )
