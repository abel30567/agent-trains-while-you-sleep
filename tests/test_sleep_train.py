"""Tests for the sleep-training loop. Standard library unittest only."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sleep_train import (
    MockAgent, OvernightLoop, TaskEnvironment, TraceStore, Trajectory,
    analyze, builtin_tasks, check_discriminates, cluster_failures,
    generate_task_suite, guard_skill_for, held_out_tasks, synthesize_env,
)
from sleep_train.clustering import Cluster
from sleep_train.failure_analysis import Failure
from sleep_train.traces import Step, ToolCall


def _trajectory(task_id: str, steps: list[Step], success: bool = False,
                description: str = "test task") -> Trajectory:
    return Trajectory(task_id=task_id, task_description=description,
                      steps=steps, success=success)


class TestTraceStore(unittest.TestCase):
    def test_jsonl_round_trip(self):
        traj = _trajectory("t1", [
            Step(ToolCall("ls", {"path": "/"}), "docs/"),
            Step(ToolCall("cp", {"src": "/docs/a.txt", "dst": "/backup/a.txt"}),
                 "copied"),
        ], success=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traces.jsonl"
            store = TraceStore(path)
            store.append(traj)
            loaded = store.load()
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0], traj)

    def test_load_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(TraceStore(Path(tmp) / "nope.jsonl").load(), [])

    def test_extend_appends_many(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            store = TraceStore(path)
            store.extend([_trajectory(f"t{i}", []) for i in range(3)])
            self.assertEqual(len(store.load()), 3)


class TestAgent(unittest.TestCase):
    def test_clean_tasks_pass_without_skills(self):
        agent = MockAgent()
        for task in builtin_tasks()[:6]:
            self.assertTrue(agent.run(task).success, task.name)

    def test_decoy_tasks_fail_without_skills(self):
        agent = MockAgent()
        for task in builtin_tasks()[6:]:
            self.assertFalse(agent.run(task).success, task.name)

    def test_decoy_tasks_pass_with_skills(self):
        agent = MockAgent(skills=[
            "verify-directory: match exactly",
            "verify-file: match exactly",
        ])
        for task in builtin_tasks():
            self.assertTrue(agent.run(task).success, task.name)

    def test_trajectory_records_skills(self):
        agent = MockAgent(skills=["verify-directory: x"])
        trace = agent.run(builtin_tasks()[0])
        self.assertEqual(trace.skills, ["verify-directory: x"])


class TestFailureAnalysis(unittest.TestCase):
    def setUp(self):
        self.tasks = {t.name: t for t in builtin_tasks()}

    def test_wrong_directory_classification(self):
        task = self.tasks["t07-config-dir"]
        trace = MockAgent().run(task)
        failure = analyze(trace, task)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.type, "WRONG_DIRECTORY")
        self.assertEqual(failure.signature, "config~configs")
        self.assertEqual(failure.first_failing_step, 1)
        self.assertIn("configs", failure.evidence)

    def test_wrong_file_classification(self):
        task = self.tasks["t09-report-file"]
        trace = MockAgent().run(task)
        failure = analyze(trace, task)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.type, "WRONG_FILE")
        self.assertEqual(failure.signature, "report.csv~report_final.csv")
        self.assertEqual(failure.first_failing_step, 3)

    def test_success_has_no_failure(self):
        task = self.tasks["t01-notes"]
        trace = MockAgent().run(task)
        self.assertIsNone(analyze(trace, task))

    def test_missing_check_classification(self):
        # A blind copy: cp attempted with no prior ls of the directory.
        task = self.tasks["t01-notes"]
        trace = _trajectory("t01-notes", [
            Step(ToolCall("cp", {"src": "/home/user/docs/notes.txt",
                                 "dst": "/backup/notes.txt"}),
                 "cp: /home/user/docs/notes.txt: No such file", ok=False),
        ])
        failure = analyze(trace, task)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.type, "MISSING_CHECK")


class TestClustering(unittest.TestCase):
    def test_larger_cluster_ranks_first(self):
        failures = [
            Failure("a", "WRONG_FILE", 3, "x~y", "e"),
            Failure("b", "WRONG_FILE", 3, "x~y", "e"),
            Failure("c", "WRONG_FILE", 3, "x~y", "e"),
            Failure("d", "WRONG_DIRECTORY", 1, "p~q", "e"),
        ]
        clusters = cluster_failures(failures)
        self.assertEqual(clusters[0].signature, "x~y")
        self.assertEqual(clusters[0].count, 3)
        self.assertEqual(clusters[1].signature, "p~q")

    def test_severity_breaks_count_ties(self):
        # One WRONG_DIRECTORY (severity 3) outranks one WRONG_FILE (2).
        failures = [
            Failure("a", "WRONG_FILE", 3, "x~y", "e"),
            Failure("b", "WRONG_DIRECTORY", 1, "p~q", "e"),
        ]
        clusters = cluster_failures(failures)
        self.assertEqual(clusters[0].type, "WRONG_DIRECTORY")


class TestEnvSynthesis(unittest.TestCase):
    def _cluster(self, ftype: str) -> Cluster:
        return Cluster(type=ftype, signature="test",
                       failures=[Failure("t", ftype, 0, "test", "e")])

    def test_synth_dir_env_reproduces_failure_for_naive_agent(self):
        env = synthesize_env(self._cluster("WRONG_DIRECTORY"), seed=42)
        naive = MockAgent().run(env)
        self.assertFalse(naive.success)
        failure = analyze(naive, env)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.type, "WRONG_DIRECTORY")

    def test_synth_file_env_reproduces_failure_for_naive_agent(self):
        env = synthesize_env(self._cluster("WRONG_FILE"), seed=42)
        naive = MockAgent().run(env)
        self.assertFalse(naive.success)
        failure = analyze(naive, env)
        self.assertIsNotNone(failure)
        self.assertEqual(failure.type, "WRONG_FILE")

    def test_synth_envs_pass_for_skilled_agent(self):
        for ftype in ("WRONG_DIRECTORY", "WRONG_FILE"):
            cluster = self._cluster(ftype)
            env = synthesize_env(cluster, seed=123)
            skilled = MockAgent(skills=[guard_skill_for(cluster)])
            self.assertTrue(skilled.run(env).success, ftype)

    def test_synth_envs_discriminate(self):
        for ftype in ("WRONG_DIRECTORY", "WRONG_FILE"):
            cluster = self._cluster(ftype)
            for seed in (1, 2, 3):
                env = synthesize_env(cluster, seed=seed)
                self.assertTrue(check_discriminates(env, cluster),
                                (ftype, seed))


class TestOvernightLoop(unittest.TestCase):
    def test_loop_improves_held_out_pass_rate(self):
        loop = OvernightLoop()
        report = loop.run()
        self.assertGreater(report.after["held_out"], report.before["held_out"])
        self.assertGreater(report.after["suite"], report.before["suite"])

    def test_train_keeps_passing_traces_only(self):
        loop = OvernightLoop()
        loop.collect()
        loop.analyze()
        loop.cluster()
        loop.train()
        self.assertEqual(loop.kept_traces, 6)
        self.assertEqual(loop.discarded_traces, 4)
        self.assertEqual(len(loop.skills), 2)
        self.assertTrue(any("verify-directory" in s for s in loop.skills))
        self.assertTrue(any("verify-file" in s for s in loop.skills))

    def test_generated_suite_is_seeded_and_deterministic(self):
        a = generate_task_suite(seed=5)
        b = generate_task_suite(seed=5)
        self.assertEqual([t.name for t in a], [t.name for t in b])
        self.assertEqual([t.fs for t in a], [t.fs for t in b])

    def test_held_out_tasks_differ_from_training_tasks(self):
        train_names = {t.name for t in builtin_tasks()}
        held_names = {t.name for t in held_out_tasks()}
        self.assertTrue(train_names.isdisjoint(held_names))


class TestDemo(unittest.TestCase):
    def test_demo_runs_without_error(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "demo.py"], cwd=root,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("100.0%", result.stdout)
        self.assertIn("held-out", result.stdout)


class TestSampleTraces(unittest.TestCase):
    def test_sample_traces_are_valid_jsonl(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "sample_traces.jsonl"
        self.assertTrue(path.exists(), "examples/sample_traces.jsonl missing")
        with path.open() as fh:
            lines = [line for line in fh if line.strip()]
        self.assertGreaterEqual(len(lines), 3)
        traces = [Trajectory.from_json(line) for line in lines]
        types = {t.success for t in traces}
        self.assertIn(True, types)   # at least one success
        self.assertIn(False, types)  # at least one failure


if __name__ == "__main__":
    unittest.main()
