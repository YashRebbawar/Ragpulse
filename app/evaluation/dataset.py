"""Evaluation dataset loading and versioning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from app.evaluation.base import EvalSample


class DatasetError(ValueError):
    pass


@dataclass(slots=True)
class EvalDataset:
    name: str
    version: str
    description: str
    samples: list[EvalSample]
    content_hash: str

    @property
    def categories(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.samples:
            counts[s.category] = counts.get(s.category, 0) + 1
        return counts

    def subset(self, limit: int | None) -> EvalDataset:
        if not limit or limit >= len(self.samples):
            return self
        return EvalDataset(self.name, self.version, self.description, self.samples[:limit], _hash(self.samples[:limit]))


def _hash(samples: list[EvalSample]) -> str:
    canonical = json.dumps([asdict(s) for s in samples], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_dataset(path: Path) -> EvalDataset:
    if not path.exists():
        raise DatasetError(f"Evaluation dataset not found: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid dataset JSON: {exc}") from exc
    raw_samples = data.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise DatasetError("Dataset must contain a non-empty 'samples' list")
    samples: list[EvalSample] = []
    seen: set[str] = set()
    for i, raw in enumerate(raw_samples):
        try:
            sample = EvalSample(
                id=str(raw["id"]),
                question=str(raw["question"]).strip(),
                reference=str(raw["reference"]).strip(),
                reference_contexts=[str(c) for c in raw.get("reference_contexts", [])],
                category=str(raw.get("category", "factual")),
                source_documents=[str(d) for d in raw.get("source_documents", [])],
            )
        except KeyError as exc:
            raise DatasetError(f"Sample {i} is missing required field {exc}") from exc
        if not sample.question or not sample.reference:
            raise DatasetError(f"Sample {sample.id} has an empty question or reference")
        if sample.id in seen:
            raise DatasetError(f"Duplicate sample id: {sample.id}")
        seen.add(sample.id)
        samples.append(sample)
    return EvalDataset(
        name=str(data.get("name", path.stem)),
        version=str(data.get("version", "unversioned")),
        description=str(data.get("description", "")),
        samples=samples,
        content_hash=_hash(samples),
    )
