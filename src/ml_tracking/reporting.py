"""Markdown, HTML, and plain-text reports."""
from __future__ import annotations

import html
from typing import Any

from .comparison import compare_runs, metric_leaderboard
from .models import Experiment, Run
from .utils import format_ts
from .visualization import sparkline


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def run_report_markdown(run: Run) -> str:
    lines = [f"## Run: {run.name}", "",
             f"- ID: `{run.id}`",
             f"- Experiment: `{run.experiment_id}`",
             f"- Status: **{run.status}**",
             f"- Started: {format_ts(run.started_at)}",
             f"- Ended: {format_ts(run.ended_at)}",
             f"- Tags: {', '.join(run.tags) or '-'}"]
    if run.notes:
        lines.append(f"- Notes: {run.notes}")
    lines += ["", "### Parameters", ""]
    if run.params:
        lines += ["| Parameter | Value |", "|---|---|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in sorted(run.params.items())]
    else:
        lines.append("_No parameters logged._")
    lines += ["", "### Metrics", ""]
    if run.metric_keys():
        lines += ["| Metric | Latest | Best (max) | Points | Trend |",
                  "|---|---|---|---|---|"]
        for key in run.metric_keys():
            series = run.metric_series(key)
            lines.append(
                f"| {key} | {_fmt(run.latest_metric(key))} | "
                f"{_fmt(run.best_metric(key))} | {len(series)} | "
                f"{sparkline([m.value for m in series])} |")
    else:
        lines.append("_No metrics logged._")
    lines += ["", "### Artifacts", ""]
    if run.artifacts:
        lines += ["| Name | Kind | Size (bytes) | Checksum |", "|---|---|---|---|"]
        lines += [f"| {a.name} | {a.kind} | {a.size_bytes} | `{a.checksum[:12]}` |"
                  for a in run.artifacts]
    else:
        lines.append("_No artifacts logged._")
    return "\n".join(lines) + "\n"


def experiment_report_markdown(experiment: Experiment, runs: list[Run],
                               primary_metric: str | None = None) -> str:
    lines = [f"# Experiment: {experiment.name}", "",
             experiment.description or "_No description._", "",
             f"- ID: `{experiment.id}`",
             f"- Archived: {experiment.archived}",
             f"- Tags: {', '.join(experiment.tags) or '-'}",
             f"- Runs: {len(runs)}",
             f"- Created: {format_ts(experiment.created_at)}", ""]
    if runs:
        lines += ["## Runs", "",
                  "| Run | Status | " +
                  " | ".join(sorted({k for r in runs for k in r.metric_keys()})) + " |",
                  "|---|---|" + "---|" * len({k for r in runs for k in r.metric_keys()})]
        metric_keys = sorted({k for r in runs for k in r.metric_keys()})
        for run in runs:
            cells = " | ".join(_fmt(run.latest_metric(k)) for k in metric_keys)
            lines.append(f"| {run.name} | {run.status} | {cells} |")
        lines.append("")
    if primary_metric and runs:
        board = metric_leaderboard(runs, primary_metric)
        if board:
            lines += [f"## Leaderboard: {primary_metric}", "",
                      "| Rank | Run | Value |", "|---|---|---|"]
            lines += [f"| {row['rank']} | {row['name']} | {_fmt(row['value'])} |"
                      for row in board]
            lines.append("")
    for run in runs:
        lines.append(run_report_markdown(run))
    return "\n".join(lines)


def comparison_markdown(runs: list[Run]) -> str:
    table = compare_runs(runs)
    names = [r["name"] for r in table["runs"]]
    lines = ["| Field | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for key, values in table["params"].items():
        lines.append(f"| param.{key} | " + " | ".join(_fmt(v) for v in values) + " |")
    for key, values in table["metrics"].items():
        lines.append(f"| metric.{key} | " + " | ".join(_fmt(v) for v in values) + " |")
    return "\n".join(lines) + "\n"


def experiment_report_html(experiment: Experiment, runs: list[Run]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(r.name)}</td><td>{html.escape(r.status)}</td>"
        f"<td>{html.escape(', '.join(f'{k}={_fmt(r.latest_metric(k))}' for k in r.metric_keys()))}</td></tr>"
        for r in runs)
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(experiment.name)}</title></head><body>"
        f"<h1>Experiment: {html.escape(experiment.name)}</h1>"
        f"<p>{html.escape(experiment.description)}</p>"
        f"<p>Runs: {len(runs)}</p>"
        "<table><thead><tr><th>Run</th><th>Status</th><th>Metrics</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></body></html>\n")


def experiment_report_text(experiment: Experiment, runs: list[Run]) -> str:
    lines = [f"Experiment: {experiment.name} ({experiment.id})",
             f"Runs: {len(runs)}", ""]
    for run in runs:
        metrics = ", ".join(f"{k}={_fmt(run.latest_metric(k))}"
                            for k in run.metric_keys()) or "no metrics"
        lines.append(f"- {run.name} [{run.status}] {metrics}")
    return "\n".join(lines) + "\n"
