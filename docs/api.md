# API Reference

## `Tracker(store_path=None, config=None)`

### Experiments
- `create_experiment(name, description="", tags=None) -> Experiment`
- `get_experiment(id_or_name) -> Experiment`
- `list_experiments(include_archived=False, tag=None) -> list[Experiment]`
- `archive_experiment(id)`, `delete_experiment(id, delete_runs=False)`

### Runs
- `start_run(experiment_id, name=None, params=None, tags=None, status="running")`
- `get_run(id_or_unique_name)`, `list_runs(experiment_id, status, tag, expression, sort_by, descending)`
- `finish_run(id)`, `fail_run(id, reason="")`, `kill_run(id)`, `delete_run(id)`
- `run_context(experiment_id, ...)` — context manager; finishes on success,
  fails and re-raises on exception.

### Logging
- `log_param(run_id, key, value)`, `log_params(run_id, dict)`
- `log_metric(run_id, key, value, step=None)` — step auto-increments.
- `log_metrics(run_id, dict, step=None)`
- `metric_history(run_id, key)`, `metric_summary(run_id, key)`
- `add_tag(run_id, tag)`, `set_notes(run_id, notes)`
- `log_artifact(run_id, name, kind="other", content=None, uri="")`
- `list_artifacts(run_id=None, kind=None)`

### Datasets & models
- `register_dataset(name, version, rows, features, content, source, split, tags)`
- `get_dataset(id_or_name)`, `list_datasets(name=None)`, `attach_dataset(run_id, dataset_id)`
- `register_model(name, run_id="", description="", metrics=None) -> ModelVersion`
- `transition_model(name, version, stage)` — demotes siblings in
  `staging`/`production` to `archived`.
- `list_models()`, `list_model_versions(name=None, stage=None)`

### Analysis & reporting
- `best_run(experiment_id, metric, maximize=None, use_best=False)`
- `leaderboard(experiment_id, metric, maximize=True, limit=10)`
- `compare(run_ids) -> dict` (params/metrics tables + best per metric)
- `experiment_report(id, fmt="markdown"|"html"|"text", primary_metric=None)`
- `run_report(run_id)`, `export_runs_csv(...)`, `export_metrics_csv(...)`
- `export_json()`, `Tracker.from_state(state)`, `stats()`, `save()`

## Errors

All errors derive from `TrackingError`: `ValidationError`, `NotFoundError`,
`DuplicateError`, `StateTransitionError`, `StorageError`, `QueryError`.

## Subsystem modules

`metrics` (statistics), `parameters` (search spaces), `query` (expression
language), `comparison`, `reporting`, `visualization`, `export`, `audit`,
`registry`, `lifecycle`, `storage`, `validation`, `config`.
