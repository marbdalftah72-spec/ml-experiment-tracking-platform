"""Configuration for a Tracker instance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import ValidationError


@dataclass
class TrackerConfig:
    store_path: str | None = None
    max_runs_per_experiment: int = 10000
    max_metric_points_per_run: int = 100000
    default_metric_maximize: bool = True
    audit_enabled: bool = True
    autosave: bool = True

    def validate(self) -> "TrackerConfig":
        if self.max_runs_per_experiment <= 0:
            raise ValidationError("max_runs_per_experiment must be positive")
        if self.max_metric_points_per_run <= 0:
            raise ValidationError("max_metric_points_per_run must be positive")
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrackerConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValidationError(f"unknown config keys: {sorted(unknown)}")
        return cls(**known).validate()

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))
