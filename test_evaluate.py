"""Tests for evaluate.py. They do not need Ollama.

Run with:  python3 -m unittest -v
"""

import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr

import evaluate as ev
from fake_ollama import FakeOllama

EXERCISE_W, BENCHMARK_W = ev.load_weights()
SETTINGS = {"command": "python3 evaluate.py", "runs": 2, "trials": 1, "sizes": "3, 5", "seed": 1}
INFO = {"version": "test", "models": {}}


def noisy_client(prompt, model, temperature, schema):
    """A pretend LLM: correct at temperature 0, sometimes swaps two objects when
    warmer, and wraps its JSON in Markdown fences when no schema is given."""
    line = prompt.split("lightest to heaviest: ", 1)[1].split("\n", 1)[0]
    objects = [name.strip() for name in line.split(",")]
    weights = {**BENCHMARK_W, **EXERCISE_W}
    ordered = sorted(objects, key=lambda name: weights[name])
    noisy_client.calls += 1
    if temperature > 0 and noisy_client.calls % 2 == 0:
        ordered[0], ordered[1] = ordered[1], ordered[0]
    reply = json.dumps({"objects": ordered})
    return reply if schema is not None else "```json\n" + reply + "\n```"


noisy_client.calls = 0


class MetricTests(unittest.TestCase):
    def test_rank_agreement(self):
        ref = ["a", "b", "c"]
        self.assertEqual(ev.rank_agreement(["a", "b", "c"], ref), (1.0, 1.0))
        self.assertEqual(ev.rank_agreement(["c", "b", "a"], ref), (-1.0, 0.0))
        tau, pairwise = ev.rank_agreement(["b", "a", "c"], ref)  # one swap: 2 of 3 pairs right
        self.assertAlmostEqual(pairwise, 2 / 3)
        self.assertAlmostEqual(tau, 1 / 3)

    def test_reference_order(self):
        self.assertEqual(ev.reference_order(["book", "paperclip", "pencil"], EXERCISE_W),
                         ["paperclip", "pencil", "book"])

    def test_benchmark_weights_are_well_separated(self):
        weights = sorted(BENCHMARK_W.values())
        for lighter, heavier in zip(weights, weights[1:]):
            self.assertGreaterEqual(heavier / lighter, 2.5)


class PlanTests(unittest.TestCase):
    def test_number_of_calls(self):
        jobs = ev.plan_jobs(EXERCISE_W, BENCHMARK_W, runs=10, trials=5, sizes=(3, 5, 8, 12))
        counts = {}
        for job in jobs:
            counts[job[0]] = counts.get(job[0], 0) + 1
        self.assertEqual(counts, {"E1": 20, "E2": 6, "E3": 20, "E4": 20})

    def test_e2_uses_all_six_orders(self):
        jobs = [j for j in ev.plan_jobs(EXERCISE_W, BENCHMARK_W) if j[0] == "E2"]
        self.assertEqual(len({tuple(j[3]) for j in jobs}), 6)

    def test_e3_sets_are_valid_and_reproducible(self):
        first = ev.plan_jobs(EXERCISE_W, BENCHMARK_W, sizes=(3, 12), seed=7)
        again = ev.plan_jobs(EXERCISE_W, BENCHMARK_W, sizes=(3, 12), seed=7)
        self.assertEqual(first, again)
        for job in (j for j in first if j[0] == "E3"):
            objects, reference = job[3], job[4]
            self.assertEqual(len(set(objects)), len(objects))
            self.assertEqual(sorted(objects), sorted(reference))


class RunTests(unittest.TestCase):
    def test_run_trial_scores_a_wrong_order(self):
        job = ("E1", "temperature 0", 1, ["pencil", "book", "paperclip"],
               ["paperclip", "pencil", "book"], 0.0, True)
        trial = ev.run_trial(lambda *a: json.dumps({"objects": ["pencil", "paperclip", "book"]}),
                             "m", job)
        self.assertTrue(trial.valid)
        self.assertFalse(trial.exact)
        self.assertAlmostEqual(trial.pairwise_accuracy, 2 / 3)

    def test_run_all_writes_report_and_csv(self):
        jobs = ev.plan_jobs(EXERCISE_W, BENCHMARK_W, runs=2, trials=1, sizes=(3, 5), seed=1)
        with tempfile.TemporaryDirectory() as out:
            trials = ev.run_all(noisy_client, ["model-a", "model-b"], jobs, out, SETTINGS, INFO,
                                log=io.StringIO())
            with open(os.path.join(out, "report.md"), encoding="utf-8") as handle:
                report = handle.read()
            with open(os.path.join(out, "raw_results.csv"), encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(trials), 2 * len(jobs))
        self.assertEqual(len(rows), 2 * len(jobs))
        for heading in ["## Key observations", "## E1. Repeatability", "## E2. Input-order sensitivity",
                        "## E3. List length", "## E4. JSON reliability"]:
            self.assertIn(heading, report)
        self.assertIn("**model-b**", report)
        # Fenced JSON is not valid JSON, so prompt-only replies all fail in this fake.
        self.assertIn("against 0/2 (0%) with the prompt alone", report)
        self.assertNotIn("Partial run", report)

    def test_partial_results_are_saved(self):
        calls = {"n": 0}

        def client(*args):
            calls["n"] += 1
            if calls["n"] > 3:
                raise KeyboardInterrupt
            return noisy_client(*args)

        jobs = ev.plan_jobs(EXERCISE_W, BENCHMARK_W, runs=2, trials=1, sizes=(3,), seed=1)
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaises(KeyboardInterrupt):
                ev.run_all(client, ["m"], jobs, out, SETTINGS, INFO, log=io.StringIO())
            with open(os.path.join(out, "report.md"), encoding="utf-8") as handle:
                self.assertIn("Partial run", handle.read())


class FakeServerTests(unittest.TestCase):
    def test_quick_run_against_fake_server(self):
        with FakeOllama() as server, tempfile.TemporaryDirectory() as out:
            with redirect_stderr(io.StringIO()):
                code = ev.main(["--host", server.url, "--quick", "--out", out])
            with open(os.path.join(out, "report.md"), encoding="utf-8") as handle:
                report = handle.read()
        self.assertEqual(code, 0)
        self.assertIn("Ollama version: 0.0.0-fake", report)
        self.assertIn("digest: abc123def456", report)
        self.assertIn("at temperature 0, 3/3 runs gave the correct order", report)

    def test_missing_model_is_reported_before_running(self):
        with FakeOllama() as server:
            err = io.StringIO()
            with redirect_stderr(err):
                code = ev.main(["--host", server.url, "--models", "llama3.2,qwen2.5:3b"])
            self.assertEqual(server.requests, [])
        self.assertEqual(code, 1)
        self.assertIn("ollama pull qwen2.5:3b", err.getvalue())

    def test_server_not_running(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = ev.main(["--host", "http://127.0.0.1:9", "--quick"])
        self.assertEqual(code, 1)
        self.assertIn("make sure Ollama is installed and running", err.getvalue())


if __name__ == "__main__":
    unittest.main()
