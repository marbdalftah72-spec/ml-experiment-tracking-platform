# User Guide

## Concepts

- **Experiment** — a named collection of runs attacking one problem.
- **Run** — one training execution with parameters, metric time series,
  tags, notes, artifacts, and a lifecycle status.
- **Dataset** — a versioned data snapshot (rows, features, split, checksum).
- **Model version** — a registered model produced by a run, moving through
  stages: `none → staging → production → archived`.

## Typical workflow

```python
from ml_tracking import Tracker

tracker = Tracker(store_path="./ml_store")
exp = tracker.create_experiment("fraud-detection", tags=["tabular"])
dataset = tracker.register_dataset("transactions", version="3",
                                   rows=120000, features=42, split="train")

for lr in (0.01, 0.003, 0.001):
    with tracker.run_context(exp.id, name=f"lr-{lr}", params={"lr": lr}) as run:
        tracker.attach_dataset(run.id, dataset.id)
        for epoch in range(1, 6):
            tracker.log_metrics(run.id,
                                {"accuracy": 0.8 + epoch * 0.02, "loss": 1 / epoch},
                                step=epoch)

best = tracker.best_run(exp.id, "accuracy")
version = tracker.register_model("fraud-model", run_id=best.id)
tracker.transition_model("fraud-model", version.version, "production")
print(tracker.experiment_report(exp.id, primary_metric="accuracy"))
```

## Searching runs

```python
tracker.list_runs(expression="metric.accuracy > 0.9 and status == finished")
tracker.list_runs(expression="param.lr < 0.01 or tag:vision")
tracker.list_runs(sort_by="metric.accuracy", descending=True)
```

## Hyperparameter search spaces

```python
from ml_tracking import ParameterSpace, ParameterSpec

space = ParameterSpace([
    ParameterSpec("lr", "float", low=1e-4, high=0.1, log_scale=True),
    ParameterSpec("epochs", "int", low=5, high=50),
    ParameterSpec("optimizer", "choice", choices=["sgd", "adam"]),
])
for params in space.random_samples(20, seed=7):
    ...  # start a run with these params
grid = space.grid({"lr": [0.01, 0.001], "epochs": [10],
                   "optimizer": ["sgd", "adam"]})
```

## Persistence

Pass `store_path` for a JSON file store (atomic writes). Omit it for a
pure in-memory tracker (tests, notebooks). `export_json()` dumps the whole
state; `Tracker.from_state(state)` restores it.
