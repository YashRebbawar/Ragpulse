"""Configuration fingerprinting: identify any change that can affect RAG quality."""

from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Any

FINGERPRINT_FIELDS = (
    "embedding_provider",
    "embedding_model",
    "embedding_dimensions",
    "llm_provider",
    "llm_model",
    "llm_temperature",
    "chunk_size",
    "chunk_overlap",
    "retrieval_strategy",
    "top_k",
    "similarity_threshold",
    "min_relevance_score",
    "reranker",
    "prompt_version",
    "dataset_version",
)


def fingerprint_config(config: dict[str, Any], dataset_version: str | None = None) -> str:
    """Stable SHA-256 (truncated to 16 hex chars) over the quality-relevant configuration."""
    data = {key: config.get(key) for key in FINGERPRINT_FIELDS if key != "dataset_version"}
    data["dataset_version"] = dataset_version if dataset_version is not None else config.get("dataset_version")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def diff_configs(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, dict[str, Any]]:
    keys = sorted(set(baseline) | set(current))
    return {
        k: {"baseline": baseline.get(k), "current": current.get(k)} for k in keys if baseline.get(k) != current.get(k)
    }


def git_commit() -> str | None:
    import os

    for var in ("GITHUB_SHA", "GIT_COMMIT"):
        if os.environ.get(var):
            return os.environ[var][:40]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False)
        return out.stdout.strip()[:40] or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None
