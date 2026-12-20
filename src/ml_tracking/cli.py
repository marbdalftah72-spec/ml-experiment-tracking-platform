"""Command-line interface: ``python -m ml_tracking --store DIR <command>``."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .errors import TrackingError
from .tracking import Tracker
from .visualization import bar_chart, line_chart, sparkline


def _parse_kv(pairs: list[str] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise TrackingError(f"expected key=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        try:
            value: Any = int(raw)
        except ValueError:
            try:
                value = float(raw)
            except ValueError:
                value = raw
        result[key] = value
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-tracking",
        description="ML Experiment Tracking Platform")
    parser.add_argument("--store", default="./ml_store",
                        help="path to the JSON store directory")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="initialise an empty store")
    sub.add_parser("stats", help="print store statistics as JSON")
    sub.add_parser("demo", help="create demo experiment data")

    p = sub.add_parser("create-experiment")
    p.add_argument("name")
    p.add_argument("--description", default="")
    p.add_argument("--tags", default="")

    p = sub.add_parser("list-experiments")
    p.add_argument("--all", action="store_true", help="include archived")

    p = sub.add_parser("archive-experiment")
    p.add_argument("experiment")

    p = sub.add_parser("start-run")
    p.add_argument("experiment")
    p.add_argument("--name", default=None)
    p.add_argument("--param", action="append", default=[])
    p.add_argument("--tags", default="")

    p = sub.add_parser("log-metric")
    p.add_argument("run")
    p.add_argument("key")
    p.add_argument("value", type=float)
    p.add_argument("--step", type=int, default=None)

    p = sub.add_parser("log-param")
    p.add_argument("run")
    p.add_argument("pair", help="key=value")

    for name in ("finish-run", "fail-run", "kill-run", "show-run"):
        p = sub.add_parser(name)
        p.add_argument("run")

    p = sub.add_parser("list-runs")
    p.add_argument("--experiment", default=None)
    p.add_argument("--status", default=None)
    p.add_argument("--query", default=None,
                   help="e.g. 'metric.accuracy > 0.9 and status == finished'")
    p.add_argument("--sort", default="started_at")

    p = sub.add_parser("best-run")
    p.add_argument("experiment")
    p.add_argument("metric")
    p.add_argument("--minimize", action="store_true")

    p = sub.add_parser("leaderboard")
    p.add_argument("experiment")
    p.add_argument("metric")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("report")
    p.add_argument("experiment")
    p.add_argument("--format", choices=("markdown", "html", "text"),
                   default="markdown")
    p.add_argument("--metric", default=None)

    p = sub.add_parser("export")
    p.add_argument("--format", choices=("csv", "metrics-csv", "json"),
                   default="csv")
    p.add_argument("--experiment", default=None)

    p = sub.add_parser("chart")
    p.add_argument("run")
    p.add_argument("metric")

    p = sub.add_parser("register-dataset")
    p.add_argument("name")
    p.add_argument("--version", default="1")
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--features", type=int, default=0)
    p.add_argument("--split", default="")

    sub.add_parser("list-datasets")

    p = sub.add_parser("register-model")
    p.add_argument("name")
    p.add_argument("--run", default="")

    p = sub.add_parser("transition-model")
    p.add_argument("name")
    p.add_argument("version", type=int)
    p.add_argument("stage")

    sub.add_parser("list-models")
    return parser


def _demo(tracker: Tracker) -> None:
    try:
        experiment = tracker.create_experiment(
            "demo-classifier", "Demo experiment created by the CLI",
            tags=["demo"])
    except TrackingError:
        experiment = tracker.get_experiment("demo-classifier")
    configs = [
        ("baseline", {"lr": 0.01, "epochs": 5}, [0.70, 0.78, 0.82]),
        ("tuned", {"lr": 0.003, "epochs": 10}, [0.72, 0.85, 0.91]),
        ("deep", {"lr": 0.001, "epochs": 20}, [0.68, 0.84, 0.89]),
    ]
    for name, params, accuracies in configs:
        run = tracker.start_run(experiment.id, name=name, params=params,
                                tags=["demo"])
        for step, accuracy in enumerate(accuracies, start=1):
            tracker.log_metric(run.id, "accuracy", accuracy, step=step)
            tracker.log_metric(run.id, "loss", round(1.0 - accuracy, 4), step=step)
        tracker.log_artifact(run.id, f"{name}.bin", kind="model",
                             content=f"weights-{name}")
        tracker.finish_run(run.id)
    dataset = tracker.register_dataset("demo-data", version="1", rows=10000,
                                       features=24, split="train",
                                       content="demo-dataset")
    best = tracker.best_run(experiment.id, "accuracy")
    print(f"experiment: {experiment.id} ({experiment.name})")
    print(f"dataset: {dataset.id} ({dataset.name} v{dataset.version})")
    if best is not None:
        print(f"best run: {best.id} ({best.name}) "
              f"accuracy={best.latest_metric('accuracy')}")
        version = tracker.register_model("demo-classifier-model", run_id=best.id)
        tracker.transition_model("demo-classifier-model", version.version, "staging")
        print(f"model: demo-classifier-model v{version.version} (staging)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracker = Tracker(store_path=args.store)
    try:
        command = args.command
        if command == "init":
            tracker.save()
            print(f"initialised store at {args.store}")
        elif command == "stats":
            print(json.dumps(tracker.stats(), indent=2, sort_keys=True))
        elif command == "demo":
            _demo(tracker)
        elif command == "create-experiment":
            exp = tracker.create_experiment(args.name, args.description,
                                            tags=args.tags or None)
            print(exp.id)
        elif command == "list-experiments":
            for exp in tracker.list_experiments(include_archived=args.all):
                print(f"{exp.id}\t{exp.name}\tarchived={exp.archived}")
        elif command == "archive-experiment":
            exp = tracker.archive_experiment(args.experiment)
            print(f"archived {exp.id}")
        elif command == "start-run":
            run = tracker.start_run(args.experiment, name=args.name,
                                    params=_parse_kv(args.param),
                                    tags=args.tags or None)
            print(run.id)
        elif command == "log-metric":
            point = tracker.log_metric(args.run, args.key, args.value,
                                       step=args.step)
            print(f"{point.key}={point.value} step={point.step}")
        elif command == "log-param":
            run = tracker.log_params(args.run, _parse_kv([args.pair]))
            print(json.dumps(run.params, sort_keys=True))
        elif command == "finish-run":
            print(tracker.finish_run(args.run).status)
        elif command == "fail-run":
            print(tracker.fail_run(args.run).status)
        elif command == "kill-run":
            print(tracker.kill_run(args.run).status)
        elif command == "show-run":
            print(tracker.run_report(args.run))
        elif command == "list-runs":
            runs = tracker.list_runs(experiment_id=args.experiment,
                                     status=args.status,
                                     expression=args.query, sort_by=args.sort)
            for run in runs:
                metrics = ",".join(f"{k}={run.latest_metric(k)}"
                                   for k in run.metric_keys())
                print(f"{run.id}\t{run.name}\t{run.status}\t{metrics}")
        elif command == "best-run":
            best = tracker.best_run(args.experiment, args.metric,
                                    maximize=not args.minimize)
            if best is None:
                print("no run carries that metric")
                return 1
            print(f"{best.id}\t{best.name}\t{args.metric}={best.latest_metric(args.metric)}")
        elif command == "leaderboard":
            board = tracker.leaderboard(args.experiment, args.metric,
                                        limit=args.limit)
            print(bar_chart([row["name"] for row in board],
                            [row["value"] for row in board]))
        elif command == "report":
            print(tracker.experiment_report(args.experiment, fmt=args.format,
                                            primary_metric=args.metric))
        elif command == "export":
            if args.format == "csv":
                print(tracker.export_runs_csv(args.experiment), end="")
            elif args.format == "metrics-csv":
                print(tracker.export_metrics_csv(args.experiment), end="")
            else:
                print(tracker.export_json(), end="")
        elif command == "chart":
            history = tracker.metric_history(args.run, args.metric)
            values = [p.value for p in history]
            print(f"{args.metric}: {sparkline(values)}")
            print(line_chart(values))
        elif command == "register-dataset":
            dataset = tracker.register_dataset(
                args.name, version=args.version, rows=args.rows,
                features=args.features, split=args.split)
            print(dataset.id)
        elif command == "list-datasets":
            for dataset in tracker.list_datasets():
                print(f"{dataset.id}\t{dataset.name}\tv{dataset.version}\t"
                      f"rows={dataset.rows}")
        elif command == "register-model":
            version = tracker.register_model(args.name, run_id=args.run)
            print(f"{version.model_name} v{version.version} ({version.id})")
        elif command == "transition-model":
            version = tracker.transition_model(args.name, args.version, args.stage)
            print(f"{version.model_name} v{version.version} -> {version.stage}")
        elif command == "list-models":
            for version in tracker.list_model_versions():
                print(f"{version.model_name}\tv{version.version}\t{version.stage}")
        else:  # pragma: no cover - argparse restricts choices
            raise TrackingError(f"unknown command {command!r}")
    except TrackingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
