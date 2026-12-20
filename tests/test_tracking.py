import tempfile
import unittest
from pathlib import Path

from ml_tracking import Tracker
from ml_tracking.errors import (DuplicateError, NotFoundError,
                                StateTransitionError, ValidationError)


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()
        self.exp = self.tracker.create_experiment("clf", "desc", tags=["vision"])

    def make_run(self, name="r1", accuracy=0.9, params=None):
        run = self.tracker.start_run(self.exp.id, name=name,
                                     params=params or {"lr": 0.01})
        self.tracker.log_metric(run.id, "accuracy", accuracy, step=1)
        return run

    def test_create_experiment(self):
        self.assertEqual(self.exp.name, "clf")
        self.assertEqual(self.exp.tags, ["vision"])
        self.assertTrue(self.exp.id.startswith("exp-"))

    def test_duplicate_experiment_rejected(self):
        with self.assertRaises(DuplicateError):
            self.tracker.create_experiment("clf")

    def test_get_experiment_by_name(self):
        self.assertEqual(self.tracker.get_experiment("clf").id, self.exp.id)

    def test_get_missing_experiment(self):
        with self.assertRaises(NotFoundError):
            self.tracker.get_experiment("nope")

    def test_invalid_experiment_name(self):
        with self.assertRaises(ValidationError):
            self.tracker.create_experiment("")

    def test_start_and_finish_run(self):
        run = self.make_run()
        finished = self.tracker.finish_run(run.id)
        self.assertEqual(finished.status, "finished")
        self.assertIsNotNone(finished.ended_at)
        self.assertIsNotNone(finished.duration_seconds)

    def test_finish_twice_rejected(self):
        run = self.make_run()
        self.tracker.finish_run(run.id)
        with self.assertRaises(StateTransitionError):
            self.tracker.finish_run(run.id)

    def test_fail_and_kill_run(self):
        r1 = self.make_run("a")
        self.assertEqual(self.tracker.fail_run(r1.id, "boom").status, "failed")
        self.assertIn("boom", self.tracker.get_run(r1.id).notes)
        r2 = self.make_run("b")
        self.assertEqual(self.tracker.kill_run(r2.id).status, "killed")

    def test_log_metric_auto_step(self):
        run = self.tracker.start_run(self.exp.id)
        self.tracker.log_metric(run.id, "loss", 1.0)
        point = self.tracker.log_metric(run.id, "loss", 0.5)
        self.assertEqual(point.step, 1)

    def test_log_metrics_batch(self):
        run = self.tracker.start_run(self.exp.id)
        points = self.tracker.log_metrics(run.id, {"acc": 0.5, "loss": 0.5}, step=3)
        self.assertEqual(len(points), 2)
        self.assertTrue(all(p.step == 3 for p in points))

    def test_invalid_metric_value(self):
        run = self.tracker.start_run(self.exp.id)
        for bad in (float("nan"), float("inf"), "high", True):
            with self.assertRaises(ValidationError):
                self.tracker.log_metric(run.id, "acc", bad)

    def test_invalid_metric_key_and_step(self):
        run = self.tracker.start_run(self.exp.id)
        with self.assertRaises(ValidationError):
            self.tracker.log_metric(run.id, "bad key!", 1.0)
        with self.assertRaises(ValidationError):
            self.tracker.log_metric(run.id, "acc", 1.0, step=-1)

    def test_log_params_merge(self):
        run = self.make_run(params={"lr": 0.1})
        self.tracker.log_param(run.id, "epochs", 5)
        self.assertEqual(self.tracker.get_run(run.id).params,
                         {"lr": 0.1, "epochs": 5})

    def test_metric_history_and_summary(self):
        run = self.tracker.start_run(self.exp.id)
        for step, value in enumerate([0.1, 0.5, 0.9]):
            self.tracker.log_metric(run.id, "acc", value, step=step)
        self.assertEqual(len(self.tracker.metric_history(run.id, "acc")), 3)
        summary = self.tracker.metric_summary(run.id, "acc")
        self.assertAlmostEqual(summary["mean"], 0.5)
        self.assertEqual(summary["max"], 0.9)

    def test_metric_summary_missing(self):
        run = self.tracker.start_run(self.exp.id)
        with self.assertRaises(NotFoundError):
            self.tracker.metric_summary(run.id, "acc")

    def test_best_run_maximize_and_minimize(self):
        self.make_run("low", 0.7)
        best = self.make_run("high", 0.95)
        self.assertEqual(self.tracker.best_run(self.exp.id, "accuracy").id, best.id)
        worst = self.tracker.best_run(self.exp.id, "accuracy", maximize=False)
        self.assertEqual(worst.name, "low")

    def test_best_run_none_when_no_metric(self):
        self.make_run()
        self.assertIsNone(self.tracker.best_run(self.exp.id, "f1"))

    def test_leaderboard_order(self):
        self.make_run("a", 0.8)
        self.make_run("b", 0.9)
        board = self.tracker.leaderboard(self.exp.id, "accuracy")
        self.assertEqual([row["name"] for row in board], ["b", "a"])
        self.assertEqual(board[0]["rank"], 1)

    def test_archive_blocks_new_runs(self):
        self.tracker.archive_experiment(self.exp.id)
        self.assertEqual(self.tracker.list_experiments(), [])
        self.assertEqual(len(self.tracker.list_experiments(True)), 1)
        with self.assertRaises(ValidationError):
            self.tracker.start_run(self.exp.id)

    def test_delete_experiment_requires_flag(self):
        self.make_run()
        with self.assertRaises(ValidationError):
            self.tracker.delete_experiment(self.exp.id)
        self.tracker.delete_experiment(self.exp.id, delete_runs=True)
        self.assertEqual(self.tracker.list_runs(), [])

    def test_run_context_success_and_failure(self):
        with self.tracker.run_context(self.exp.id, name="ctx") as run:
            self.tracker.log_metric(run.id, "acc", 1.0)
        self.assertEqual(self.tracker.get_run(run.id).status, "finished")
        with self.assertRaises(RuntimeError):
            with self.tracker.run_context(self.exp.id, name="bad"):
                raise RuntimeError("kaboom")
        failed = self.tracker.list_runs(status="failed")
        self.assertEqual(len(failed), 1)

    def test_tags_and_notes(self):
        run = self.make_run()
        self.tracker.add_tag(run.id, "prod")
        self.tracker.add_tag(run.id, "prod")
        self.tracker.set_notes(run.id, "hello")
        stored = self.tracker.get_run(run.id)
        self.assertEqual(stored.tags, ["prod"])
        self.assertEqual(stored.notes, "hello")

    def test_artifacts(self):
        run = self.make_run()
        artifact = self.tracker.log_artifact(run.id, "model.bin", kind="model",
                                             content=b"weights")
        self.assertEqual(artifact.size_bytes, 7)
        self.assertEqual(len(artifact.checksum), 64)
        self.assertEqual(len(self.tracker.list_artifacts(kind="model")), 1)
        with self.assertRaises(ValidationError):
            self.tracker.log_artifact(run.id, "x", kind="bogus")

    def test_datasets_and_attach(self):
        dataset = self.tracker.register_dataset("data", rows=100, features=4,
                                                split="train", content="abc")
        run = self.make_run()
        self.tracker.attach_dataset(run.id, dataset.id)
        self.assertEqual(self.tracker.get_run(run.id).dataset_ids, [dataset.id])
        with self.assertRaises(DuplicateError):
            self.tracker.register_dataset("data")

    def test_model_registry_flow(self):
        run = self.make_run()
        v1 = self.tracker.register_model("clf-model", run_id=run.id)
        self.assertEqual(v1.version, 1)
        self.assertEqual(v1.metrics["accuracy"], 0.9)
        self.tracker.transition_model("clf-model", 1, "production")
        v2 = self.tracker.register_model("clf-model", run_id=run.id)
        self.tracker.transition_model("clf-model", v2.version, "production")
        versions = self.tracker.list_model_versions("clf-model")
        self.assertEqual(versions[0].stage, "archived")  # demoted
        self.assertEqual(versions[1].stage, "production")
        self.assertEqual(self.tracker.list_models(), ["clf-model"])

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = str(Path(tmp) / "store")
            tracker = Tracker(store_path=store)
            exp = tracker.create_experiment("persisted")
            run = tracker.start_run(exp.id, name="r", params={"lr": 0.2})
            tracker.log_metric(run.id, "accuracy", 0.88, step=1)
            tracker.finish_run(run.id)
            reloaded = Tracker(store_path=store)
            self.assertEqual(reloaded.get_experiment("persisted").id, exp.id)
            loaded_run = reloaded.get_run(run.id)
            self.assertEqual(loaded_run.status, "finished")
            self.assertEqual(loaded_run.latest_metric("accuracy"), 0.88)
            self.assertGreater(len(reloaded.audit.events), 0)

    def test_stats(self):
        self.make_run()
        stats = self.tracker.stats()
        self.assertEqual(stats["experiments"], 1)
        self.assertEqual(stats["runs"], 1)
        self.assertEqual(stats["metric_points"], 1)

    def test_reports_and_exports(self):
        self.make_run()
        markdown = self.tracker.experiment_report(self.exp.id,
                                                  primary_metric="accuracy")
        self.assertIn("# Experiment: clf", markdown)
        self.assertIn("Leaderboard", markdown)
        self.assertIn("<html", self.tracker.experiment_report(self.exp.id, fmt="html"))
        self.assertIn("Experiment: clf",
                      self.tracker.experiment_report(self.exp.id, fmt="text"))
        with self.assertRaises(ValidationError):
            self.tracker.experiment_report(self.exp.id, fmt="pdf")
        self.assertIn("metric.accuracy", self.tracker.export_runs_csv())
        self.assertIn("accuracy", self.tracker.export_metrics_csv())
        self.assertIn('"experiments"', self.tracker.export_json())

    def test_compare(self):
        a = self.make_run("a", 0.8, {"lr": 0.1})
        b = self.make_run("b", 0.9, {"lr": 0.01})
        table = self.tracker.compare([a.id, b.id])
        self.assertEqual(table["metrics"]["accuracy"], [0.8, 0.9])
        self.assertEqual(table["best"]["accuracy"], b.id)

    def test_audit_log(self):
        self.make_run()
        actions = [e.action for e in self.tracker.audit.events]
        self.assertIn("create", actions)
        self.assertIn("start_run", actions)
        self.assertTrue(self.tracker.audit.by_action("log_metric"))


if __name__ == "__main__":
    unittest.main()
