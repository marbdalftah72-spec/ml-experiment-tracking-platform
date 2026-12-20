"""Core domain models: experiments, runs, metrics, artifacts, datasets, models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .utils import format_ts, new_id, now_ts


@dataclass
class MetricPoint:
    key: str
    value: float
    step: int = 0
    timestamp: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "value": self.value, "step": self.step,
                "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricPoint":
        return cls(key=data["key"], value=float(data["value"]),
                   step=int(data.get("step", 0)),
                   timestamp=float(data.get("timestamp", 0.0)))


@dataclass
class Artifact:
    id: str
    run_id: str
    name: str
    kind: str = "other"
    size_bytes: int = 0
    checksum: str = ""
    uri: str = ""
    created_at: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Artifact":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class Run:
    id: str
    experiment_id: str
    name: str
    status: str = "running"
    params: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    metrics: list[MetricPoint] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    dataset_ids: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=now_ts)
    ended_at: float | None = None

    @property
    def duration_seconds(self) -> float | None:
        if self.ended_at is None:
            return None
        return max(0.0, self.ended_at - self.started_at)

    def metric_series(self, key: str) -> list[MetricPoint]:
        return sorted((m for m in self.metrics if m.key == key),
                      key=lambda m: (m.step, m.timestamp))

    def metric_keys(self) -> list[str]:
        return sorted({m.key for m in self.metrics})

    def latest_metric(self, key: str) -> float | None:
        series = self.metric_series(key)
        return series[-1].value if series else None

    def best_metric(self, key: str, maximize: bool = True) -> float | None:
        values = [m.value for m in self.metrics if m.key == key]
        if not values:
            return None
        return max(values) if maximize else min(values)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "experiment_id": self.experiment_id,
            "name": self.name, "status": self.status,
            "params": dict(self.params), "tags": list(self.tags),
            "metrics": {k: self.latest_metric(k) for k in self.metric_keys()},
            "started_at": format_ts(self.started_at),
            "ended_at": format_ts(self.ended_at),
            "duration_seconds": self.duration_seconds,
            "artifact_count": len(self.artifacts),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "experiment_id": self.experiment_id,
            "name": self.name, "status": self.status,
            "params": self.params, "tags": self.tags, "notes": self.notes,
            "metrics": [m.to_dict() for m in self.metrics],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "dataset_ids": self.dataset_ids,
            "started_at": self.started_at, "ended_at": self.ended_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Run":
        return cls(
            id=data["id"], experiment_id=data["experiment_id"],
            name=data["name"], status=data.get("status", "running"),
            params=dict(data.get("params", {})), tags=list(data.get("tags", [])),
            notes=data.get("notes", ""),
            metrics=[MetricPoint.from_dict(m) for m in data.get("metrics", [])],
            artifacts=[Artifact.from_dict(a) for a in data.get("artifacts", [])],
            dataset_ids=list(data.get("dataset_ids", [])),
            started_at=float(data.get("started_at", 0.0)),
            ended_at=data.get("ended_at"),
        )


@dataclass
class Experiment:
    id: str
    name: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    archived: bool = False
    created_at: float = field(default_factory=now_ts)
    updated_at: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Experiment":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class Dataset:
    id: str
    name: str
    version: str = "1"
    rows: int = 0
    features: int = 0
    checksum: str = ""
    source: str = ""
    split: str = ""
    tags: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Dataset":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class ModelVersion:
    id: str
    model_name: str
    version: int
    run_id: str = ""
    stage: str = "none"
    description: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    created_at: float = field(default_factory=now_ts)

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelVersion":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def make_experiment(name: str, description: str = "", tags: list[str] | None = None) -> Experiment:
    return Experiment(id=new_id("exp"), name=name, description=description,
                      tags=list(tags or []))


def make_run(experiment_id: str, name: str, params: dict[str, Any] | None = None,
             tags: list[str] | None = None, status: str = "running") -> Run:
    return Run(id=new_id("run"), experiment_id=experiment_id, name=name,
               status=status, params=dict(params or {}), tags=list(tags or []))
