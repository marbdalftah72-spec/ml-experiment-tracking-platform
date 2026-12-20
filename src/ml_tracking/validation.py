"""Input validation rules shared by the API, CLI, and importers."""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

from .errors import ValidationError

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-/]{0,127}$")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-/]{0,127}$")

RUN_STATUSES = ("scheduled", "running", "finished", "failed", "killed")
MODEL_STAGES = ("none", "staging", "production", "archived")
ARTIFACT_KINDS = ("model", "dataset", "plot", "report", "checkpoint", "other")


def validate_name(name: Any, field: str = "name") -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValidationError(f"{field} must be a non-empty string")
    name = name.strip()
    if not _NAME_RE.match(name):
        raise ValidationError(f"{field} contains unsupported characters: {name!r}")
    return name


def validate_key(key: Any, field: str = "key") -> str:
    if not isinstance(key, str) or not _KEY_RE.match(key.strip()):
        raise ValidationError(f"{field} is not a valid key: {key!r}")
    return key.strip()


def validate_tags(tags: Iterable[Any] | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    result: list[str] = []
    for tag in tags:
        tag = validate_key(tag, "tag")
        if tag not in result:
            result.append(tag)
    return result


def validate_metric_value(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"metric value must be numeric, got {type(value).__name__}")
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        raise ValidationError("metric value must be finite (not NaN/inf)")
    return value


def validate_step(step: Any) -> int:
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValidationError("step must be an integer")
    if step < 0:
        raise ValidationError("step must be >= 0")
    return step


def validate_param_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ValidationError("parameter value must be finite")
        return value
    if isinstance(value, (list, tuple)):
        return [validate_param_value(v) for v in value]
    raise ValidationError(f"unsupported parameter type: {type(value).__name__}")


def validate_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValidationError("params must be a dict")
    return {validate_key(k, "parameter"): validate_param_value(v) for k, v in params.items()}


def validate_status(status: str) -> str:
    if status not in RUN_STATUSES:
        raise ValidationError(f"status must be one of {RUN_STATUSES}, got {status!r}")
    return status


def validate_stage(stage: str) -> str:
    if stage not in MODEL_STAGES:
        raise ValidationError(f"stage must be one of {MODEL_STAGES}, got {stage!r}")
    return stage


def validate_artifact_kind(kind: str) -> str:
    if kind not in ARTIFACT_KINDS:
        raise ValidationError(f"artifact kind must be one of {ARTIFACT_KINDS}, got {kind!r}")
    return kind


def validate_non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{field} must be a non-negative integer")
    return value
