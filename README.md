# ML Experiment Tracking Platform

A runnable, dependency-free machine-learning experiment tracking
tool written with the Python standard library only.

Track experiments, runs, parameters, time-series metrics, artifacts,
datasets, and registered model versions. Query and compare runs, find the
best run for a metric, generate Markdown / HTML / text reports, export to
CSV / JSON, draw terminal charts, and persist everything to a local JSON
store — all from a Python API or a command-line interface.

## Features

- **Experiments & runs** — full lifecycle (`scheduled → running →
  finished / failed / killed`), tags, notes, archival.
- **Parameters** — typed logging plus parameter-space definitions with
  grid expansion, seeded random sampling, and validation against
  type / range / choice constraints.
- **Metrics** — step-wise time series, summaries (mean, median, stdev,
  percentiles), moving averages, linear-trend slope, best-value lookup.
- **Artifacts** — registry with SHA-256 checksums, sizes, and kinds.
- **Datasets** — versioned dataset records with row/feature counts,
  checksums, and split metadata.
- **Model registry** — registered models with versions and stage
  transitions (`none → staging → production → archived`).
- **Query engine** — structured filters and a safe expression language
  such as `metric.accuracy > 0.9 and status == finished`.
- **Comparison & reporting** — run comparison tables, experiment reports
  in Markdown, HTML, and plain text.
- **Visualization** — Unicode sparklines and ASCII bar / line charts for
  terminals.
- **Export** — runs and metrics to CSV, whole-store JSON export/import.
- **Audit log** — every mutating operation recorded as an event.
- **Persistence** — atomic JSON file store; in-memory mode for tests.
- **CLI** — `init`, `create-experiment`, `start-run`, `log-metric`,
  `finish-run`, `list-runs`, `best-run`, `report`, `export`, `demo`, …

## Requirements

- Python 3.10 or newer. No third-party packages.

## Quick start (API)

```python
import sys
sys.path.insert(0, "src")

from ml_tracking import Tracker

tracker = Tracker(store_path="./ml_store")   # omit for in-memory
exp = tracker.create_experiment("image-classifier", tags=["vision"])
run = tracker.start_run(exp.id, name="baseline",
                        params={"lr": 0.01, "epochs": 10})
tracker.log_metric(run.id, "accuracy", 0.82, step=1)
tracker.log_metric(run.id, "accuracy", 0.91, step=2)
tracker.log_artifact(run.id, "model.bin", content=b"weights", kind="model")
tracker.finish_run(run.id)

print(tracker.best_run(exp.id, "accuracy").name)
print(tracker.experiment_report(exp.id))          # Markdown
```

## Quick start (CLI)

```bash
export PYTHONPATH=src
python -m ml_tracking --store ./ml_store demo
python -m ml_tracking --store ./ml_store list-experiments
python -m ml_tracking --store ./ml_store list-runs
python -m ml_tracking --store ./ml_store best-run <experiment-id> accuracy
python -m ml_tracking --store ./ml_store report <experiment-id>
python -m ml_tracking --store ./ml_store export --format csv
```

## Project layout

```
src/ml_tracking/
  __init__.py      public API surface
  __main__.py      python -m ml_tracking entry point
  errors.py        exception hierarchy
  utils.py         ids, timestamps, hashing, flattening
  validation.py    input validation rules
  models.py        Experiment, Run, Metric, Artifact, Dataset, ModelVersion
  config.py        TrackerConfig
  storage.py       atomic JSON persistence
  metrics.py       statistics over metric series
  parameters.py    parameter spaces, grid / random search
  artifacts.py     artifact registry helpers
  datasets.py      dataset registry helpers
  registry.py      model registry and stage transitions
  lifecycle.py     run / model state machines
  query.py         structured + expression filtering
  comparison.py    run comparison and ranking
  reporting.py     Markdown / HTML / text reports
  visualization.py sparklines and ASCII charts
  export.py        CSV / JSON export and import
  audit.py         audit event log
  tracking.py      Tracker facade (the API)
  cli.py           argparse command-line interface
tests/             unittest suite (50+ tests)
docs/              architecture, API, CLI, data model, user guide
examples/          runnable example scripts
```

## Running tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Documentation

- [User guide](docs/user_guide.md)
- [API reference](docs/api.md)
- [CLI reference](docs/cli.md)
- [Architecture](docs/architecture.md)
- [Data model](docs/data_model.md)

## Author

Ammar Abdel Fattah (عمار عبد الفتاح) — AI Engineer

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![ML Experiment Tracking cover](https://capsule-render.vercel.app/api?type=waving&color=0:42275a,100:734b6d&height=160&section=header&text=ML%20Experiment%20Tracking&fontSize=38&fontColor=ffffff&animation=fadeIn)

![ML Experiment Tracking repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=ml-experiment-tracking-platform&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
