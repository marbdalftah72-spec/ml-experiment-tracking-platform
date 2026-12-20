"""Tracker: the main API-like facade over every subsystem."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from . import comparison, export as export_mod, query as query_mod, reporting
from .artifacts import build_artifact
from .audit import AuditLog
from .config import TrackerConfig
from .datasets import build_dataset, dataset_key
from .errors import DuplicateError, NotFoundError, ValidationError
from .lifecycle import assert_run_transition
from .metrics import summarize
from .models import (Artifact, Dataset, Experiment, MetricPoint, ModelVersion,
                     Run, make_experiment, make_run)
from .registry import ModelRegistry
from .storage import JsonStore, empty_state
from .utils import now_ts
from .validation import (validate_key, validate_metric_value, validate_name,
                         validate_params, validate_status, validate_step,
                         validate_tags)


class Tracker:
    """Experiment tracking client.

    >>> tracker = Tracker()
    >>> exp = tracker.create_experiment("demo")
    >>> run = tracker.start_run(exp.id, params={"lr": 0.1})
    >>> tracker.log_metric(run.id, "accuracy", 0.9)
    >>> tracker.finish_run(run.id).status
    'finished'
    """

    def __init__(self, store_path: str | None = None,
                 config: TrackerConfig | None = None):
        self.config = (config or TrackerConfig(store_path=store_path)).validate()
        if store_path is not None:
            self.config.store_path = store_path
        self._store = JsonStore(self.config.store_path) if self.config.store_path else None
        self.experiments: dict[str, Experiment] = {}
        self.runs: dict[str, Run] = {}
        self.datasets: dict[str, Dataset] = {}
        self.registry = ModelRegistry()
        self.audit = AuditLog(enabled=self.config.audit_enabled)
        if self._store is not None:
            self._load(self._store.load())

    # ------------------------------------------------------------------ io
    def _load(self, state: dict[str, Any]) -> None:
        self.experiments = {k: Experiment.from_dict(v)
                            for k, v in state.get("experiments", {}).items()}
        self.runs = {k: Run.from_dict(v) for k, v in state.get("runs", {}).items()}
        self.datasets = {k: Dataset.from_dict(v)
                         for k, v in state.get("datasets", {}).items()}
        self.registry = ModelRegistry(
            [ModelVersion.from_dict(v) for v in state.get("models", [])])
        self.audit = AuditLog.from_list(state.get("audit", []),
                                        enabled=self.config.audit_enabled)

    def state_dict(self) -> dict[str, Any]:
        state = empty_state()
        state["experiments"] = {k: v.to_dict() for k, v in self.experiments.items()}
        state["runs"] = {k: v.to_dict() for k, v in self.runs.items()}
        state["datasets"] = {k: v.to_dict() for k, v in self.datasets.items()}
        state["models"] = [v.to_dict() for v in self.registry.versions]
        state["audit"] = self.audit.to_list()
        return state

    def save(self) -> None:
        if self._store is not None:
            self._store.save(self.state_dict())

    def _mutated(self, action: str, entity_type: str, entity_id: str,
                 detail: str = "") -> None:
        self.audit.record(action, entity_type, entity_id, detail)
        if self.config.autosave:
            self.save()

    def export_json(self) -> str:
        return export_mod.to_json(self.state_dict())

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "Tracker":
        tracker = cls()
        tracker._load(state)
        return tracker

    # ---------------------------------------------------------- experiments
    def create_experiment(self, name: str, description: str = "",
                          tags: list[str] | str | None = None) -> Experiment:
        name = validate_name(name, "experiment name")
        if any(e.name == name and not e.archived for e in self.experiments.values()):
            raise DuplicateError(f"active experiment named {name!r} already exists")
        experiment = make_experiment(name, description, validate_tags(tags))
        self.experiments[experiment.id] = experiment
        self._mutated("create", "experiment", experiment.id, name)
        return experiment

    def get_experiment(self, experiment_id: str) -> Experiment:
        # Accept an id or an exact name for CLI convenience.
        if experiment_id in self.experiments:
            return self.experiments[experiment_id]
        for experiment in self.experiments.values():
            if experiment.name == experiment_id:
                return experiment
        raise NotFoundError(f"experiment not found: {experiment_id!r}")

    def list_experiments(self, include_archived: bool = False,
                         tag: str | None = None) -> list[Experiment]:
        result = list(self.experiments.values())
        if not include_archived:
            result = [e for e in result if not e.archived]
        if tag is not None:
            result = [e for e in result if tag in e.tags]
        return sorted(result, key=lambda e: e.created_at)

    def archive_experiment(self, experiment_id: str) -> Experiment:
        experiment = self.get_experiment(experiment_id)
        experiment.archived = True
        experiment.updated_at = now_ts()
        self._mutated("archive", "experiment", experiment.id)
        return experiment

    def delete_experiment(self, experiment_id: str, delete_runs: bool = False) -> None:
        experiment = self.get_experiment(experiment_id)
        child_runs = [r for r in self.runs.values()
                      if r.experiment_id == experiment.id]
        if child_runs and not delete_runs:
            raise ValidationError(
                f"experiment has {len(child_runs)} runs; pass delete_runs=True")
        for run in child_runs:
            del self.runs[run.id]
        del self.experiments[experiment.id]
        self._mutated("delete", "experiment", experiment.id)

    # ------------------------------------------------------------------ runs
    def start_run(self, experiment_id: str, name: str | None = None,
                  params: dict[str, Any] | None = None,
                  tags: list[str] | str | None = None,
                  status: str = "running") -> Run:
        experiment = self.get_experiment(experiment_id)
        if experiment.archived:
            raise ValidationError("cannot start a run in an archived experiment")
        siblings = [r for r in self.runs.values() if r.experiment_id == experiment.id]
        if len(siblings) >= self.config.max_runs_per_experiment:
            raise ValidationError("max_runs_per_experiment reached")
        status = validate_status(status)
        if status not in ("scheduled", "running"):
            raise ValidationError("a new run must start as scheduled or running")
        run_name = validate_name(name, "run name") if name else f"run-{len(siblings) + 1}"
        run = make_run(experiment.id, run_name, validate_params(params),
                       validate_tags(tags), status=status)
        self.runs[run.id] = run
        experiment.updated_at = now_ts()
        self._mutated("start_run", "run", run.id, run_name)
        return run

    def get_run(self, run_id: str) -> Run:
        if run_id in self.runs:
            return self.runs[run_id]
        matches = [r for r in self.runs.values() if r.name == run_id]
        if len(matches) == 1:
            return matches[0]
        raise NotFoundError(f"run not found: {run_id!r}")

    def list_runs(self, experiment_id: str | None = None,
                  status: str | None = None, tag: str | None = None,
                  expression: str | None = None,
                  sort_by: str = "started_at", descending: bool = False) -> list[Run]:
        exp_id = self.get_experiment(experiment_id).id if experiment_id else None
        result = query_mod.filter_runs(list(self.runs.values()),
                                       expression=expression, status=status,
                                       tag=tag, experiment_id=exp_id)
        return query_mod.sort_runs(result, by=sort_by, descending=descending)

    def _transition_run(self, run_id: str, target: str) -> Run:
        run = self.get_run(run_id)
        assert_run_transition(run.status, target)
        run.status = target
        if target in ("finished", "failed", "killed"):
            run.ended_at = now_ts()
        if target == "running":
            run.ended_at = None
        self._mutated(f"run_{target}", "run", run.id)
        return run

    def finish_run(self, run_id: str) -> Run:
        return self._transition_run(run_id, "finished")

    def fail_run(self, run_id: str, reason: str = "") -> Run:
        run = self._transition_run(run_id, "failed")
        if reason:
            run.notes = (run.notes + f"\nFailed: {reason}").strip()
            self.save()
        return run

    def kill_run(self, run_id: str) -> Run:
        return self._transition_run(run_id, "killed")

    def delete_run(self, run_id: str) -> None:
        run = self.get_run(run_id)
        del self.runs[run.id]
        self._mutated("delete", "run", run.id)

    @contextmanager
    def run_context(self, experiment_id: str, name: str | None = None,
                    params: dict[str, Any] | None = None,
                    tags: list[str] | None = None) -> Iterator[Run]:
        """Start a run; finish on success, fail (and re-raise) on error."""
        run = self.start_run(experiment_id, name=name, params=params, tags=tags)
        try:
            yield run
        except BaseException as exc:
            self.fail_run(run.id, reason=str(exc))
            raise
        else:
            self.finish_run(run.id)

    # ------------------------------------------------------- params/metrics
    def log_param(self, run_id: str, key: str, value: Any) -> Run:
        return self.log_params(run_id, {key: value})

    def log_params(self, run_id: str, params: dict[str, Any]) -> Run:
        run = self.get_run(run_id)
        run.params.update(validate_params(params))
        self._mutated("log_params", "run", run.id,
                      ",".join(sorted(params)))
        return run

    def log_metric(self, run_id: str, key: str, value: float,
                   step: int | None = None) -> MetricPoint:
        run = self.get_run(run_id)
        if len(run.metrics) >= self.config.max_metric_points_per_run:
            raise ValidationError("max_metric_points_per_run reached")
        key = validate_key(key, "metric")
        if step is None:
            existing = [m.step for m in run.metrics if m.key == key]
            step = (max(existing) + 1) if existing else 0
        point = MetricPoint(key=key, value=validate_metric_value(value),
                            step=validate_step(step))
        run.metrics.append(point)
        self._mutated("log_metric", "run", run.id, f"{key}={point.value}")
        return point

    def log_metrics(self, run_id: str, metrics: dict[str, float],
                    step: int | None = None) -> list[MetricPoint]:
        return [self.log_metric(run_id, k, v, step=step)
                for k, v in metrics.items()]

    def metric_history(self, run_id: str, key: str) -> list[MetricPoint]:
        return self.get_run(run_id).metric_series(validate_key(key, "metric"))

    def metric_summary(self, run_id: str, key: str) -> dict[str, float]:
        values = [m.value for m in self.metric_history(run_id, key)]
        if not values:
            raise NotFoundError(f"run {run_id!r} has no metric {key!r}")
        return summarize(values)

    def add_tag(self, run_id: str, tag: str) -> Run:
        run = self.get_run(run_id)
        tag = validate_key(tag, "tag")
        if tag not in run.tags:
            run.tags.append(tag)
        self._mutated("add_tag", "run", run.id, tag)
        return run

    def set_notes(self, run_id: str, notes: str) -> Run:
        run = self.get_run(run_id)
        run.notes = str(notes)
        self._mutated("set_notes", "run", run.id)
        return run

    # -------------------------------------------------------------- artifacts
    def log_artifact(self, run_id: str, name: str, kind: str = "other",
                     content: bytes | str | None = None, uri: str = "") -> Artifact:
        run = self.get_run(run_id)
        artifact = build_artifact(run.id, name, kind=kind, content=content, uri=uri)
        run.artifacts.append(artifact)
        self._mutated("log_artifact", "artifact", artifact.id, name)
        return artifact

    def list_artifacts(self, run_id: str | None = None,
                       kind: str | None = None) -> list[Artifact]:
        runs = [self.get_run(run_id)] if run_id else list(self.runs.values())
        result = [a for run in runs for a in run.artifacts]
        if kind is not None:
            result = [a for a in result if a.kind == kind]
        return result

    # --------------------------------------------------------------- datasets
    def register_dataset(self, name: str, version: str = "1", rows: int = 0,
                         features: int = 0, content: bytes | str | None = None,
                         source: str = "", split: str = "",
                         tags: list[str] | None = None) -> Dataset:
        dataset = build_dataset(name, version, rows, features, content=content,
                                source=source, split=split, tags=tags)
        if any(dataset_key(d) == dataset_key(dataset) for d in self.datasets.values()):
            raise DuplicateError(
                f"dataset {name!r} version {version!r} already registered")
        self.datasets[dataset.id] = dataset
        self._mutated("register_dataset", "dataset", dataset.id, name)
        return dataset

    def get_dataset(self, dataset_id: str) -> Dataset:
        if dataset_id in self.datasets:
            return self.datasets[dataset_id]
        matches = [d for d in self.datasets.values() if d.name == dataset_id]
        if len(matches) == 1:
            return matches[0]
        raise NotFoundError(f"dataset not found: {dataset_id!r}")

    def list_datasets(self, name: str | None = None) -> list[Dataset]:
        result = list(self.datasets.values())
        if name is not None:
            result = [d for d in result if d.name == name]
        return sorted(result, key=lambda d: (d.name, d.version))

    def attach_dataset(self, run_id: str, dataset_id: str) -> Run:
        run = self.get_run(run_id)
        dataset = self.get_dataset(dataset_id)
        if dataset.id not in run.dataset_ids:
            run.dataset_ids.append(dataset.id)
        self._mutated("attach_dataset", "run", run.id, dataset.id)
        return run

    # ----------------------------------------------------------------- models
    def register_model(self, model_name: str, run_id: str = "",
                       description: str = "",
                       metrics: dict[str, float] | None = None) -> ModelVersion:
        if run_id:
            run = self.get_run(run_id)
            run_id = run.id
            if metrics is None:
                metrics = {k: run.latest_metric(k) for k in run.metric_keys()}  # type: ignore[misc]
        version = self.registry.register(model_name, run_id=run_id,
                                         description=description, metrics=metrics)
        self._mutated("register_model", "model", version.id,
                      f"{model_name} v{version.version}")
        return version

    def transition_model(self, model_name: str, version: int,
                         stage: str) -> ModelVersion:
        result = self.registry.transition(model_name, version, stage)
        self._mutated("transition_model", "model", result.id, stage)
        return result

    def list_models(self) -> list[str]:
        return self.registry.list_models()

    def list_model_versions(self, model_name: str | None = None,
                            stage: str | None = None) -> list[ModelVersion]:
        return self.registry.list_versions(model_name, stage)

    # ------------------------------------------------------ analysis/reporting
    def best_run(self, experiment_id: str | None, metric: str,
                 maximize: bool | None = None, use_best: bool = False) -> Run | None:
        if maximize is None:
            maximize = self.config.default_metric_maximize
        runs = self.list_runs(experiment_id=experiment_id)
        return comparison.best_run(runs, validate_key(metric, "metric"),
                                   maximize=maximize, use_best=use_best)

    def leaderboard(self, experiment_id: str | None, metric: str,
                    maximize: bool = True, limit: int = 10) -> list[dict[str, Any]]:
        return comparison.metric_leaderboard(
            self.list_runs(experiment_id=experiment_id), metric, maximize, limit)

    def compare(self, run_ids: list[str]) -> dict[str, Any]:
        return comparison.compare_runs([self.get_run(r) for r in run_ids])

    def experiment_report(self, experiment_id: str, fmt: str = "markdown",
                          primary_metric: str | None = None) -> str:
        experiment = self.get_experiment(experiment_id)
        runs = self.list_runs(experiment_id=experiment.id)
        if fmt == "markdown":
            return reporting.experiment_report_markdown(experiment, runs, primary_metric)
        if fmt == "html":
            return reporting.experiment_report_html(experiment, runs)
        if fmt == "text":
            return reporting.experiment_report_text(experiment, runs)
        raise ValidationError(f"unknown report format: {fmt!r}")

    def run_report(self, run_id: str) -> str:
        return reporting.run_report_markdown(self.get_run(run_id))

    def export_runs_csv(self, experiment_id: str | None = None) -> str:
        return export_mod.runs_to_csv(self.list_runs(experiment_id=experiment_id))

    def export_metrics_csv(self, experiment_id: str | None = None) -> str:
        return export_mod.metrics_to_csv(self.list_runs(experiment_id=experiment_id))

    def stats(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        for run in self.runs.values():
            statuses[run.status] = statuses.get(run.status, 0) + 1
        return {
            "experiments": len(self.experiments),
            "runs": len(self.runs),
            "runs_by_status": statuses,
            "datasets": len(self.datasets),
            "model_versions": len(self.registry.versions),
            "artifacts": sum(len(r.artifacts) for r in self.runs.values()),
            "metric_points": sum(len(r.metrics) for r in self.runs.values()),
            "audit_events": len(self.audit.events),
        }
