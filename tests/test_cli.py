import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ml_tracking.cli import main


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = str(Path(self.tmp.name) / "store")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--store", self.store, *argv])
        return code, out.getvalue(), err.getvalue()

    def test_demo_and_listing(self):
        code, out, _ = self.run_cli("demo")
        self.assertEqual(code, 0)
        self.assertIn("best run:", out)
        code, out, _ = self.run_cli("list-experiments")
        self.assertIn("demo-classifier", out)
        code, out, _ = self.run_cli("list-runs")
        self.assertIn("tuned", out)
        code, out, _ = self.run_cli("stats")
        self.assertIn('"runs": 3', out)

    def test_full_cli_flow(self):
        code, out, _ = self.run_cli("create-experiment", "exp-a",
                                    "--tags", "x,y")
        self.assertEqual(code, 0)
        exp_id = out.strip()
        code, out, _ = self.run_cli("start-run", exp_id, "--name", "r1",
                                    "--param", "lr=0.01", "--param", "epochs=5")
        run_id = out.strip()
        self.assertTrue(run_id.startswith("run-"))
        code, out, _ = self.run_cli("log-metric", run_id, "accuracy", "0.93",
                                    "--step", "1")
        self.assertIn("accuracy=0.93", out)
        code, out, _ = self.run_cli("log-param", run_id, "batch=32")
        self.assertIn('"batch": 32', out)
        code, out, _ = self.run_cli("finish-run", run_id)
        self.assertIn("finished", out)
        code, out, _ = self.run_cli("best-run", exp_id, "accuracy")
        self.assertIn("r1", out)
        code, out, _ = self.run_cli("report", exp_id, "--metric", "accuracy")
        self.assertIn("# Experiment: exp-a", out)
        code, out, _ = self.run_cli("export", "--format", "csv")
        self.assertIn("metric.accuracy", out)
        code, out, _ = self.run_cli("chart", run_id, "accuracy")
        self.assertIn("accuracy:", out)
        code, out, _ = self.run_cli("show-run", run_id)
        self.assertIn("## Run: r1", out)

    def test_query_via_cli(self):
        self.run_cli("demo")
        code, out, _ = self.run_cli(
            "list-runs", "--query",
            "metric.accuracy > 0.9 and status == finished")
        self.assertEqual(code, 0)
        self.assertIn("tuned", out)
        self.assertNotIn("baseline", out)

    def test_dataset_and_model_cli(self):
        code, out, _ = self.run_cli("register-dataset", "data-x",
                                    "--rows", "100", "--split", "train")
        self.assertEqual(code, 0)
        code, out, _ = self.run_cli("list-datasets")
        self.assertIn("data-x", out)
        code, out, _ = self.run_cli("register-model", "model-x")
        self.assertIn("v1", out)
        code, out, _ = self.run_cli("transition-model", "model-x", "1",
                                    "production")
        self.assertIn("production", out)
        code, out, _ = self.run_cli("list-models")
        self.assertIn("model-x", out)

    def test_error_returns_code_2(self):
        code, _, err = self.run_cli("best-run", "missing-exp", "accuracy")
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_init_and_leaderboard(self):
        code, out, _ = self.run_cli("init")
        self.assertIn("initialised", out)
        self.run_cli("demo")
        code, out, _ = self.run_cli("leaderboard", "demo-classifier",
                                    "accuracy")
        self.assertEqual(code, 0)
        self.assertIn("tuned", out)


if __name__ == "__main__":
    unittest.main()
