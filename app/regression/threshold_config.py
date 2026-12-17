"""Configurable regression thresholds (loaded from ``config/quality_thresholds.json``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.regression.models import ALL_METRICS


class MetricThreshold(BaseModel):
    max_degradation: float = Field(ge=0)
    mode: Literal["absolute", "relative"] = "absolute"
    critical: bool = True
    weight: float = Field(default=0.0, ge=0)
    noise_floor: float = Field(default=0.0, ge=0, description="Absolute changes below this are ignored")


DEFAULT_METRIC_THRESHOLDS: dict[str, MetricThreshold] = {
    "faithfulness": MetricThreshold(max_degradation=0.03, critical=True, weight=0.25),
    "answer_relevancy": MetricThreshold(max_degradation=0.03, critical=True, weight=0.20),
    "context_precision": MetricThreshold(max_degradation=0.05, critical=True, weight=0.20),
    "context_recall": MetricThreshold(max_degradation=0.05, critical=True, weight=0.20),
    "answer_correctness": MetricThreshold(max_degradation=0.05, critical=True, weight=0.15),
    "retrieval_latency_ms": MetricThreshold(max_degradation=0.20, mode="relative", critical=False, noise_floor=5.0),
    "generation_latency_ms": MetricThreshold(max_degradation=0.25, mode="relative", critical=False, noise_floor=5.0),
    "total_tokens": MetricThreshold(max_degradation=0.30, mode="relative", critical=False, noise_floor=10.0),
}


class ThresholdConfig(BaseModel):
    metrics: dict[str, MetricThreshold] = Field(default_factory=lambda: dict(DEFAULT_METRIC_THRESHOLDS))
    warning_ratio: float = Field(
        default=0.6, gt=0, lt=1, description="Degradation above this fraction of the threshold is a warning"
    )
    improvement_margin: float = Field(default=0.01, ge=0)
    min_samples: int = Field(default=10, ge=1)
    max_missing_ratio: float = Field(default=0.2, ge=0, le=1)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1)
    bootstrap_iterations: int = Field(default=2000, ge=100, le=100_000)
    require_significance: bool = Field(
        default=True,
        description="Breaches whose paired-bootstrap CI includes zero are downgraded to WARNING",
    )

    @model_validator(mode="after")
    def _known_metrics(self) -> ThresholdConfig:
        unknown = set(self.metrics) - set(ALL_METRICS)
        if unknown:
            raise ValueError(f"Unknown metrics in threshold config: {sorted(unknown)}")
        return self

    @classmethod
    def load(cls, path: Path | None) -> ThresholdConfig:
        if path is None or not path.exists():
            return cls()
        data = json.loads(path.read_text())
        metrics = {**DEFAULT_METRIC_THRESHOLDS}
        for name, value in data.pop("metrics", {}).items():
            metrics[name] = MetricThreshold.model_validate(value)
        return cls(metrics=metrics, **data)
