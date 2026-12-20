"""Run comparison, ranking, and best-run selection."""
from __future__ import annotations

from typing import Any

from .errors import ValidationError
from .metrics import summarize
from .models import Run


def rank_runs(runs: list[Run], metric: str, maximize: bool = True,
              use_best: bool = False) -> list[tuple[Run, float]]:
    scored: list[tuple[Run, float]] = []
    for run in runs:
        value = run.best_metric(metric, maximize) if use_best else run.latest_metric(metric)
        if value is not None:
            scored.append((run, value))
    scored.sort(key=lambda pair: pair[1], reverse=maximize)
    return scored


def best_run(runs: list[Run], metric: str, maximize: bool = True,
             use_best: bool = False) -> Run | None:
    ranked = rank_runs(runs, metric, maximize, use_best)
    return ranked[0][0] if ranked else None


def compare_runs(runs: list[Run], metrics: list[str] | None = None,
                 params: list[str] | None = None) -> dict[str, Any]:
    """Build a comparison table structure: columns per run, rows per field."""
    if not runs:
        raise ValidationError("compare_runs needs at least one run")
    metric_keys = metrics or sorted({k for r in runs for k in r.metric_keys()})
    param_keys = params or sorted({k for r in runs for k in r.params})
    return {
        "runs": [{"id": r.id, "name": r.name, "status": r.status} for r in runs],
        "params": {k: [r.params.get(k) for r in runs] for k in param_keys},
        "metrics": {k: [r.latest_metric(k) for r in runs] for k in metric_keys},
        "best": {
            k: (best_run(runs, k, maximize=True).id  # type: ignore[union-attr]
                if best_run(runs, k, maximize=True) else None)
            for k in metric_keys
        },
    }


def metric_leaderboard(runs: list[Run], metric: str, maximize: bool = True,
                       limit: int = 10) -> list[dict[str, Any]]:
    ranked = rank_runs(runs, metric, maximize)[:limit]
    return [{"rank": i + 1, "run_id": run.id, "name": run.name,
             "value": value, "status": run.status}
            for i, (run, value) in enumerate(ranked)]


def experiment_metric_stats(runs: list[Run], metric: str) -> dict[str, float] | None:
    values = [v for r in runs if (v := r.latest_metric(metric)) is not None]
    return summarize(values) if values else None


def param_metric_correlation(runs: list[Run], param: str, metric: str) -> float | None:
    """Pearson correlation between a numeric param and a metric, or None."""
    pairs = []
    for run in runs:
        p, m = run.params.get(param), run.latest_metric(metric)
        if isinstance(p, (int, float)) and not isinstance(p, bool) and m is not None:
            pairs.append((float(p), m))
    if len(pairs) < 3:
        return None
    xs = [p for p, _ in pairs]
    ys = [m for _, m in pairs]
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    den_x = sum((x - x_mean) ** 2 for x in xs)
    den_y = sum((y - y_mean) ** 2 for y in ys)
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y) ** 0.5
