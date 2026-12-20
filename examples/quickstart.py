"""Runnable quickstart: sweep a parameter space, report the winner.

Run from the project root:  PYTHONPATH=src python examples/quickstart.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_tracking import ParameterSpace, ParameterSpec, Tracker  # noqa: E402


def fake_train(lr: float, epochs: int) -> list[float]:
    """Deterministic stand-in for training: accuracy curve per epoch."""
    ceiling = 0.97 - abs(math.log10(lr) + 2.5) * 0.08
    return [round(ceiling * (1 - math.exp(-epoch / 4)), 4)
            for epoch in range(1, epochs + 1)]


def main() -> None:
    tracker = Tracker()  # in-memory; pass store_path="./ml_store" to persist
    experiment = tracker.create_experiment("quickstart", tags=["example"])
    space = ParameterSpace([
        ParameterSpec("lr", "float", low=1e-4, high=0.1, log_scale=True),
        ParameterSpec("epochs", "int", low=5, high=15),
    ])
    for index, params in enumerate(space.random_samples(6, seed=3), start=1):
        with tracker.run_context(experiment.id, name=f"sweep-{index}",
                                 params=params) as run:
            for step, accuracy in enumerate(
                    fake_train(params["lr"], params["epochs"]), start=1):
                tracker.log_metric(run.id, "accuracy", accuracy, step=step)
    best = tracker.best_run(experiment.id, "accuracy")
    print(f"Best run: {best.name} params={best.params} "
          f"accuracy={best.latest_metric('accuracy')}")
    print(tracker.experiment_report(experiment.id, primary_metric="accuracy"))


if __name__ == "__main__":
    main()
