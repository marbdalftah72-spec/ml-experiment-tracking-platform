"""CSV / JSON export helpers."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from .models import Experiment, Run
from .utils import format_ts


def runs_to_csv(runs: list[Run]) -> str:
    param_keys = sorted({k for r in runs for k in r.params})
    metric_keys = sorted({k for r in runs for k in r.metric_keys()})
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["run_id", "experiment_id", "name", "status", "started_at",
                     "ended_at"] + [f"param.{k}" for k in param_keys]
                    + [f"metric.{k}" for k in metric_keys])
    for run in runs:
        writer.writerow(
            [run.id, run.experiment_id, run.name, run.status,
             format_ts(run.started_at), format_ts(run.ended_at)]
            + [run.params.get(k, "") for k in param_keys]
            + [run.latest_metric(k) if run.latest_metric(k) is not None else ""
               for k in metric_keys])
    return buffer.getvalue()


def metrics_to_csv(runs: list[Run]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["run_id", "run_name", "metric", "step", "value", "timestamp"])
    for run in runs:
        for point in sorted(run.metrics, key=lambda m: (m.key, m.step)):
            writer.writerow([run.id, run.name, point.key, point.step,
                             point.value, format_ts(point.timestamp)])
    return buffer.getvalue()


def experiments_to_csv(experiments: list[Experiment]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["experiment_id", "name", "description", "tags",
                     "archived", "created_at"])
    for exp in experiments:
        writer.writerow([exp.id, exp.name, exp.description,
                         ";".join(exp.tags), exp.archived,
                         format_ts(exp.created_at)])
    return buffer.getvalue()


def to_json(data: Any, indent: int = 2) -> str:
    return json.dumps(data, indent=indent, sort_keys=True, default=str) + "\n"


def leaderboard_to_csv(board: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["rank", "run_id", "name", "value", "status"])
    for row in board:
        writer.writerow([row["rank"], row["run_id"], row["name"],
                         row["value"], row["status"]])
    return buffer.getvalue()
