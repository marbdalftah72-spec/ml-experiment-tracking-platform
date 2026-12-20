import unittest

from ml_tracking import metrics, visualization
from ml_tracking.artifacts import (build_artifact, safe_artifact_path,
                                   summarize_artifacts, verify_artifact)
from ml_tracking.comparison import param_metric_correlation
from ml_tracking.config import TrackerConfig
from ml_tracking.errors import QueryError, ValidationError
from ml_tracking.models import make_run
from ml_tracking.parameters import ParameterSpace, ParameterSpec
from ml_tracking.query import compile_query, filter_runs, sort_runs
from ml_tracking.registry import ModelRegistry
from ml_tracking.utils import chunked, flatten, human_bytes, slugify
from ml_tracking.validation import validate_params, validate_tags


def sample_run(name, accuracy, lr=0.01, status="finished", tags=None):
    run = make_run("exp-1", name, params={"lr": lr}, tags=tags or [], status=status)
    from ml_tracking.models import MetricPoint
    run.metrics.append(MetricPoint("accuracy", accuracy, step=1))
    return run


class MetricsTest(unittest.TestCase):
    def test_summarize(self):
        summary = metrics.summarize([1, 2, 3, 4])
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["median"], 2.5)
        self.assertEqual(summary["improvement"], 3)

    def test_percentile(self):
        self.assertEqual(metrics.percentile([0, 10], 50), 5)
        self.assertEqual(metrics.percentile([5], 95), 5)
        with self.assertRaises(ValidationError):
            metrics.percentile([1], 101)

    def test_moving_average(self):
        self.assertEqual(metrics.moving_average([1, 2, 3], window=2),
                         [1.0, 1.5, 2.5])

    def test_trend_and_improving(self):
        self.assertGreater(metrics.linear_trend_slope([1, 2, 3]), 0)
        self.assertTrue(metrics.is_improving([1, 2, 3]))
        self.assertTrue(metrics.is_improving([3, 2, 1], maximize=False))
        self.assertEqual(metrics.linear_trend_slope([1]), 0.0)

    def test_normalize_and_best_index(self):
        self.assertEqual(metrics.normalize([0, 5, 10]), [0.0, 0.5, 1.0])
        self.assertEqual(metrics.normalize([2, 2]), [0.5, 0.5])
        self.assertEqual(metrics.best_index([1, 9, 3]), 1)
        self.assertEqual(metrics.best_index([1, 9, 3], maximize=False), 0)

    def test_empty_values_rejected(self):
        with self.assertRaises(ValidationError):
            metrics.mean([])


class ParametersTest(unittest.TestCase):
    def setUp(self):
        self.space = ParameterSpace([
            ParameterSpec("lr", "float", low=0.0001, high=0.1, log_scale=True),
            ParameterSpec("epochs", "int", low=1, high=50),
            ParameterSpec("optimizer", "choice", choices=["sgd", "adam"]),
        ])

    def test_validate_params_ok(self):
        result = self.space.validate_params(
            {"lr": 0.01, "epochs": 10, "optimizer": "adam"})
        self.assertEqual(result["epochs"], 10)

    def test_validate_params_out_of_range(self):
        with self.assertRaises(ValidationError):
            self.space.validate_params({"lr": 5.0})
        with self.assertRaises(ValidationError):
            self.space.validate_params({"optimizer": "rmsprop"})
        with self.assertRaises(ValidationError):
            self.space.validate_params({"unknown": 1})

    def test_grid_expansion(self):
        grid = self.space.grid({"lr": [0.01, 0.001], "epochs": [5],
                                "optimizer": ["sgd", "adam"]})
        self.assertEqual(len(grid), 4)

    def test_random_samples_seeded_and_in_range(self):
        first = self.space.random_samples(5, seed=42)
        second = self.space.random_samples(5, seed=42)
        self.assertEqual(first, second)
        for sample in first:
            self.assertTrue(0.0001 <= sample["lr"] <= 0.1)
            self.assertIn(sample["optimizer"], ("sgd", "adam"))

    def test_from_dict_and_bad_spec(self):
        space = ParameterSpace.from_dict(
            {"depth": {"kind": "int", "low": 1, "high": 8}})
        self.assertEqual(space.specs[0].name, "depth")
        with self.assertRaises(ValidationError):
            ParameterSpec("x", "float", low=2, high=1).validate_spec()


class QueryTest(unittest.TestCase):
    def setUp(self):
        self.runs = [sample_run("a", 0.95, lr=0.001, tags=["vision"]),
                     sample_run("b", 0.80, lr=0.05),
                     sample_run("c", 0.99, status="failed")]

    def test_metric_expression(self):
        result = filter_runs(self.runs, expression="metric.accuracy > 0.9")
        self.assertEqual({r.name for r in result}, {"a", "c"})

    def test_and_or_not(self):
        result = filter_runs(
            self.runs,
            expression="metric.accuracy > 0.9 and status == finished")
        self.assertEqual([r.name for r in result], ["a"])
        result = filter_runs(self.runs, expression="not (status == failed)")
        self.assertEqual(len(result), 2)
        result = filter_runs(
            self.runs, expression="param.lr < 0.01 or metric.accuracy < 0.85")
        self.assertEqual({r.name for r in result}, {"a", "b"})

    def test_tag_and_contains(self):
        self.assertEqual(len(filter_runs(self.runs, expression="tag:vision")), 1)
        self.assertEqual(
            len(filter_runs(self.runs, expression="name contains a")), 1)

    def test_bad_query(self):
        with self.assertRaises(QueryError):
            compile_query("metric.accuracy >>")
        with self.assertRaises(QueryError):
            compile_query("")
        with self.assertRaises(QueryError):
            filter_runs(self.runs, expression="bogus == 1")

    def test_sort_runs(self):
        ordered = sort_runs(self.runs, by="metric.accuracy", descending=True)
        self.assertEqual(ordered[0].name, "c")
        with self.assertRaises(QueryError):
            sort_runs(self.runs, by="bogus")


class RegistryAndArtifactsTest(unittest.TestCase):
    def test_registry_best_and_latest(self):
        registry = ModelRegistry()
        registry.register("m", metrics={"acc": 0.8})
        registry.register("m", metrics={"acc": 0.9})
        self.assertEqual(registry.latest("m").version, 2)
        self.assertEqual(registry.best_version("m", "acc").version, 2)
        registry.transition("m", 2, "staging")
        self.assertEqual(registry.latest("m", stage="staging").version, 2)

    def test_artifact_verify_and_summary(self):
        artifact = build_artifact("run-1", "model.bin", kind="model",
                                  content=b"abc")
        self.assertTrue(verify_artifact(artifact, b"abc"))
        self.assertFalse(verify_artifact(artifact, b"xyz"))
        summary = summarize_artifacts([artifact])
        self.assertEqual(summary["total_bytes"], 3)
        self.assertEqual(summary["by_kind"], {"model": 1})

    def test_safe_artifact_path(self):
        self.assertTrue(str(safe_artifact_path("/tmp/root", "a.bin"))
                        .endswith("a.bin"))
        with self.assertRaises(ValidationError):
            safe_artifact_path("/tmp/root", "../escape.bin")


class MiscTest(unittest.TestCase):
    def test_visualization(self):
        self.assertEqual(len(visualization.sparkline([1, 2, 3])), 3)
        self.assertIn("a", visualization.bar_chart(["a", "b"], [1, 2]))
        self.assertIn("*", visualization.line_chart([1, 3, 2, 5]))
        self.assertEqual(visualization.sparkline([]), "")
        with self.assertRaises(ValidationError):
            visualization.bar_chart(["a"], [1, 2])

    def test_utils(self):
        self.assertEqual(slugify("Hello World!"), "hello-world")
        self.assertEqual(flatten({"a": {"b": 1}}), {"a.b": 1})
        self.assertEqual(chunked([1, 2, 3], 2), [[1, 2], [3]])
        self.assertEqual(human_bytes(2048), "2.0 KiB")
        self.assertEqual(human_bytes(5), "5 B")

    def test_validation_helpers(self):
        self.assertEqual(validate_tags("a, b, a"), ["a", "b"])
        self.assertEqual(validate_params({"lr": 0.1}), {"lr": 0.1})
        with self.assertRaises(ValidationError):
            validate_params({"lr": object()})

    def test_config(self):
        config = TrackerConfig.from_dict({"max_runs_per_experiment": 5})
        self.assertEqual(config.max_runs_per_experiment, 5)
        with self.assertRaises(ValidationError):
            TrackerConfig.from_dict({"bogus": 1})
        with self.assertRaises(ValidationError):
            TrackerConfig(max_runs_per_experiment=0).validate()

    def test_correlation(self):
        runs = [sample_run(f"r{i}", 0.5 + i * 0.1, lr=float(i))
                for i in range(5)]
        corr = param_metric_correlation(runs, "lr", "accuracy")
        self.assertIsNotNone(corr)
        self.assertGreater(corr, 0.99)
        self.assertIsNone(param_metric_correlation(runs[:2], "lr", "accuracy"))


if __name__ == "__main__":
    unittest.main()
