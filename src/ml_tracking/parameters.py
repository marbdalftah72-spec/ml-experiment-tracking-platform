"""Parameter spaces: grid expansion, seeded random search, validation."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any

from .errors import ValidationError
from .validation import validate_key


@dataclass
class ParameterSpec:
    """One dimension of a search space.

    Exactly one of ``choices`` or a numeric ``low``/``high`` range is used.
    ``kind`` is one of ``float``, ``int``, ``choice``.
    """
    name: str
    kind: str = "float"
    low: float | None = None
    high: float | None = None
    choices: list[Any] = field(default_factory=list)
    log_scale: bool = False

    def validate_spec(self) -> "ParameterSpec":
        validate_key(self.name, "parameter")
        if self.kind not in ("float", "int", "choice"):
            raise ValidationError(f"unknown parameter kind: {self.kind!r}")
        if self.kind == "choice":
            if not self.choices:
                raise ValidationError(f"{self.name}: choice spec needs choices")
        else:
            if self.low is None or self.high is None or self.low > self.high:
                raise ValidationError(f"{self.name}: needs low <= high")
            if self.log_scale and self.low <= 0:
                raise ValidationError(f"{self.name}: log_scale needs low > 0")
        return self

    def check_value(self, value: Any) -> Any:
        self.validate_spec()
        if self.kind == "choice":
            if value not in self.choices:
                raise ValidationError(
                    f"{self.name}={value!r} not in choices {self.choices!r}")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{self.name} must be numeric")
        if self.kind == "int" and not float(value).is_integer():
            raise ValidationError(f"{self.name} must be an integer")
        if not (self.low <= value <= self.high):  # type: ignore[operator]
            raise ValidationError(
                f"{self.name}={value} outside [{self.low}, {self.high}]")
        return int(value) if self.kind == "int" else float(value)

    def sample(self, rng: random.Random) -> Any:
        self.validate_spec()
        if self.kind == "choice":
            return rng.choice(self.choices)
        if self.kind == "int":
            return rng.randint(int(self.low), int(self.high))  # type: ignore[arg-type]
        if self.log_scale:
            import math
            return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))  # type: ignore[arg-type]
        return rng.uniform(self.low, self.high)  # type: ignore[arg-type]


class ParameterSpace:
    def __init__(self, specs: list[ParameterSpec]):
        if not specs:
            raise ValidationError("parameter space needs at least one spec")
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValidationError("duplicate parameter names in space")
        self.specs = [s.validate_spec() for s in specs]

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, Any]]) -> "ParameterSpace":
        return cls([ParameterSpec(name=name, **spec) for name, spec in data.items()])

    def validate_params(self, params: dict[str, Any], strict: bool = True) -> dict[str, Any]:
        known = {s.name for s in self.specs}
        if strict and set(params) - known:
            raise ValidationError(f"unknown parameters: {sorted(set(params) - known)}")
        return {s.name: s.check_value(params[s.name])
                for s in self.specs if s.name in params}

    def grid(self, values: dict[str, list[Any]]) -> list[dict[str, Any]]:
        """Cartesian product over explicit value lists, validated."""
        names = [s.name for s in self.specs]
        missing = [n for n in names if n not in values]
        if missing:
            raise ValidationError(f"grid missing values for: {missing}")
        combos = []
        for combo in itertools.product(*(values[n] for n in names)):
            combos.append(self.validate_params(dict(zip(names, combo))))
        return combos

    def random_samples(self, count: int, seed: int = 0) -> list[dict[str, Any]]:
        if count <= 0:
            raise ValidationError("count must be positive")
        rng = random.Random(seed)
        return [{s.name: s.sample(rng) for s in self.specs} for _ in range(count)]
