"""Statistics over metric time series."""
from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence

from .errors import ValidationError


def _clean(values: Iterable[float]) -> list[float]:
    result = [float(v) for v in values]
    if not result:
        raise ValidationError("at least one value is required")
    return result


def mean(values: Iterable[float]) -> float:
    return statistics.fmean(_clean(values))


def median(values: Iterable[float]) -> float:
    return statistics.median(_clean(values))


def stdev(values: Iterable[float]) -> float:
    data = _clean(values)
    return statistics.pstdev(data) if len(data) > 1 else 0.0


def percentile(values: Iterable[float], pct: float) -> float:
    """Linear-interpolation percentile, pct in [0, 100]."""
    if not 0 <= pct <= 100:
        raise ValidationError("percentile must be between 0 and 100")
    data = sorted(_clean(values))
    if len(data) == 1:
        return data[0]
    rank = (pct / 100.0) * (len(data) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return data[int(rank)]
    return data[low] + (data[high] - data[low]) * (rank - low)


def summarize(values: Iterable[float]) -> dict[str, float]:
    data = _clean(values)
    return {
        "count": len(data), "min": min(data), "max": max(data),
        "mean": mean(data), "median": median(data), "stdev": stdev(data),
        "p25": percentile(data, 25), "p75": percentile(data, 75),
        "p95": percentile(data, 95),
        "first": data[0], "last": data[-1],
        "improvement": data[-1] - data[0],
    }


def moving_average(values: Sequence[float], window: int = 3) -> list[float]:
    if window <= 0:
        raise ValidationError("window must be positive")
    data = [float(v) for v in values]
    return [sum(data[max(0, i - window + 1):i + 1]) /
            len(data[max(0, i - window + 1):i + 1]) for i in range(len(data))]


def linear_trend_slope(values: Sequence[float]) -> float:
    """Least-squares slope of value vs index; 0 for fewer than 2 points."""
    data = [float(v) for v in values]
    n = len(data)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(data) / n
    denom = sum((x - x_mean) ** 2 for x in range(n))
    if denom == 0:
        return 0.0
    return sum((x - x_mean) * (y - y_mean) for x, y in enumerate(data)) / denom


def is_improving(values: Sequence[float], maximize: bool = True,
                 tolerance: float = 0.0) -> bool:
    slope = linear_trend_slope(values)
    return slope > tolerance if maximize else slope < -tolerance


def best_index(values: Sequence[float], maximize: bool = True) -> int:
    data = _clean(values)
    target = max(data) if maximize else min(data)
    return data.index(target)


def normalize(values: Sequence[float]) -> list[float]:
    """Min-max normalize to [0, 1]; constant series map to 0.5."""
    data = [float(v) for v in values]
    if not data:
        return []
    lo, hi = min(data), max(data)
    if hi == lo:
        return [0.5] * len(data)
    return [(v - lo) / (hi - lo) for v in data]
