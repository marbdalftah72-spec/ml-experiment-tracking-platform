"""Model registry: versioned models with stage transitions."""
from __future__ import annotations

from .errors import NotFoundError, ValidationError
from .lifecycle import assert_stage_transition
from .models import ModelVersion
from .utils import new_id
from .validation import validate_name, validate_stage


class ModelRegistry:
    def __init__(self, versions: list[ModelVersion] | None = None):
        self.versions: list[ModelVersion] = list(versions or [])

    def register(self, model_name: str, run_id: str = "", description: str = "",
                 metrics: dict[str, float] | None = None) -> ModelVersion:
        model_name = validate_name(model_name, "model name")
        existing = [v.version for v in self.versions if v.model_name == model_name]
        version = ModelVersion(
            id=new_id("model"), model_name=model_name,
            version=(max(existing) + 1) if existing else 1,
            run_id=run_id, description=description,
            metrics=dict(metrics or {}))
        self.versions.append(version)
        return version

    def get(self, model_name: str, version: int) -> ModelVersion:
        for item in self.versions:
            if item.model_name == model_name and item.version == version:
                return item
        raise NotFoundError(f"model {model_name!r} version {version} not found")

    def list_models(self) -> list[str]:
        return sorted({v.model_name for v in self.versions})

    def list_versions(self, model_name: str | None = None,
                      stage: str | None = None) -> list[ModelVersion]:
        result = self.versions
        if model_name is not None:
            result = [v for v in result if v.model_name == model_name]
        if stage is not None:
            validate_stage(stage)
            result = [v for v in result if v.stage == stage]
        return sorted(result, key=lambda v: (v.model_name, v.version))

    def latest(self, model_name: str, stage: str | None = None) -> ModelVersion:
        candidates = self.list_versions(model_name, stage)
        if not candidates:
            raise NotFoundError(f"no versions for model {model_name!r}"
                                + (f" in stage {stage!r}" if stage else ""))
        return candidates[-1]

    def transition(self, model_name: str, version: int, stage: str,
                   archive_others_in_stage: bool = True) -> ModelVersion:
        """Move a version to a stage; by default demote siblings in that stage
        (a model has at most one production version)."""
        stage = validate_stage(stage)
        target = self.get(model_name, version)
        assert_stage_transition(target.stage, stage)
        if archive_others_in_stage and stage in ("production", "staging"):
            for other in self.versions:
                if (other.model_name == model_name and other is not target
                        and other.stage == stage):
                    other.stage = "archived"
        target.stage = stage
        return target

    def best_version(self, model_name: str, metric: str,
                     maximize: bool = True) -> ModelVersion:
        candidates = [v for v in self.list_versions(model_name) if metric in v.metrics]
        if not candidates:
            raise ValidationError(
                f"no version of {model_name!r} carries metric {metric!r}")
        return (max if maximize else min)(candidates, key=lambda v: v.metrics[metric])
