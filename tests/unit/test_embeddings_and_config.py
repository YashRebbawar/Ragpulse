from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.observability.logging import REDACTED, JsonFormatter, redact, redact_text
from app.rag.embeddings import HashingEmbedder, create_embedder, sparse_vector
from app.rag.text import content_tokens, coverage, stem, token_f1
from tests.conftest import make_settings


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = HashingEmbedder(64)
    a = emb.embed_query("rate limits for api keys")
    assert a == emb.embed_query("rate limits for api keys")
    assert len(a) == 64
    assert abs(np.linalg.norm(a) - 1.0) < 1e-9
    assert emb.identifier == "hashing:hashing-v1:64"


def test_hashing_embedder_similarity_reflects_overlap() -> None:
    emb = HashingEmbedder(384)
    q, near, far = emb.embed_documents(
        ["password length policy", "passwords must be 14 characters long policy", "parental leave weeks"]
    )
    assert np.dot(q, near) > np.dot(q, far)


def test_empty_text_embedding_is_valid() -> None:
    vec = HashingEmbedder(16).embed_query("")
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-9


def test_sparse_vector_bm25_weights() -> None:
    indices, values = sparse_vector("api api api keys")
    assert indices == sorted(indices)
    assert len(indices) == 2
    assert max(values) > min(values)
    assert sparse_vector("") == ([], [])


def test_create_embedder_default(settings: Settings) -> None:
    assert isinstance(create_embedder(settings), HashingEmbedder)


def test_text_helpers() -> None:
    assert stem("passwords") == stem("password")
    assert stem("acknowledged") == stem("acknowledge")
    assert "the" not in content_tokens("the policy")
    assert token_f1("a b c", "") == 0.0
    assert token_f1("vacation days", "vacation days") == pytest.approx(1.0)
    assert coverage("", "x") == 0.0


def test_settings_overrides_and_validation(tmp_path: Path) -> None:
    s = make_settings(tmp_path)
    o = s.with_overrides({"chunk_size": 800, "top_k": 3})
    assert (o.chunk_size, o.top_k, s.chunk_size) == (800, 3, 600)
    with pytest.raises(ValueError, match="Unknown configuration"):
        s.with_overrides({"nope": 1})
    with pytest.raises(ValueError):
        s.with_overrides({"chunk_overlap": 900})
    assert s.with_overrides(None) is s
    assert "test-admin" not in repr(s) and "test-admin" not in str(s.model_dump())
    assert s.rag_config()["llm_model"] == "extractive-v1"


def test_settings_parses_extension_list(tmp_path: Path) -> None:
    s = make_settings(tmp_path, allowed_extensions=".md, .TXT")
    assert s.allowed_extensions == [".md", ".txt"]


def test_redaction_of_keys_and_patterns() -> None:
    data = {"api_key": "abc", "nested": {"Authorization": "Bearer xyz"}, "ok": "fine", "n": 3}
    out = redact(data)
    assert out["api_key"] == REDACTED and out["nested"]["Authorization"] == REDACTED
    assert out["ok"] == "fine" and out["n"] == 3
    assert "sk-" not in redact_text("key sk-abcdefghijklmnopqrstuvwx used")
    assert redact_text("postgresql://user:hunter2@db/x") == f"postgresql://user:{REDACTED}@db/x"


def test_json_formatter_emits_redacted_json() -> None:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "token sk-aaaaaaaaaaaaaaaaaaaaaa", None, None)
    record.password = "secret-value"
    record.count = 2
    payload = json.loads(JsonFormatter().format(record))
    assert payload["password"] == REDACTED
    assert "sk-a" not in payload["message"]
    assert payload["count"] == 2 and payload["level"] == "INFO"
