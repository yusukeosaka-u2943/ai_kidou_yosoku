import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_all_110 as subject


class FullRunTests(unittest.TestCase):
    def setUp(self):
        base = Path("/dev/shm") if os.name == "posix" else Path(__file__).parent
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.counts = dict(train=2, validation=1, test=1)
        self.audit = self.root / "audit.json"
        self.record = dict(stages=[])
        self.calls = []

    def save(self, name, **values):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(schema=subject.SCHEMA, **values)), encoding="utf-8")

    def succeed(self, stage, generation):
        self.calls.append((stage, generation))
        if stage == "collect":
            self.save("collection_000_status.json", generation=0, complete=4, failed=0)
        elif stage == "train":
            self.save("models/000/training_summary.json", generation=0)
        elif stage == "dagger":
            self.save("collection_001_status.json", generation=1, complete=2, failed=0)
            self.save("models/001/training_summary.json", generation=1)
        elif stage == "evaluate":
            self.save("evaluation/001/summary.json", generation=1, complete_cases=4, failed_cases=0)
        elif stage == "verify":
            self.save("saved_results_verification.json", verified=True, episode_count=6,
                      evaluated_trajectory_count=8, initial_complete_counts=self.counts)

    def run_sequence(self, runner):
        subject.run_stages(self.root, self.root, self.counts, self.audit, self.record,
                           runner=runner, guard=lambda: None)

    def test_complete_order_and_no_duplicate_generation_one_training(self):
        self.run_sequence(self.succeed)
        self.assertEqual(self.calls, list(subject.STAGES))
        self.assertEqual(self.record["status"], "complete")
        self.assertNotIn(("train", 1), self.calls)

    def test_stage_error_stops_all_later_stages(self):
        def runner(stage, generation):
            if stage == "train":
                self.calls.append((stage, generation))
                raise subprocess.CalledProcessError(1, ["test train"])
            self.succeed(stage, generation)
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_sequence(runner)
        self.assertEqual(self.calls, [("collect", None), ("train", 0)])
        self.assertEqual(subject.read_json(self.audit)["status"], "failed")

    def test_success_exit_with_failed_evaluation_does_not_continue(self):
        def runner(stage, generation):
            self.succeed(stage, generation)
            if stage == "evaluate":
                self.save("evaluation/001/summary.json", generation=1, complete_cases=3, failed_cases=1)
        with self.assertRaisesRegex(RuntimeError, "Evaluation is incomplete"):
            self.run_sequence(runner)
        self.assertNotIn(("verify", None), self.calls)
        self.assertEqual(self.record["status"], "failed")

    def test_dagger_without_retraining_is_rejected(self):
        self.save("collection_001_status.json", generation=1, complete=2, failed=0)
        with self.assertRaises(FileNotFoundError):
            subject.validate_stage("dagger", 1, self.root, self.counts)

    def test_partial_verification_is_rejected(self):
        self.save("saved_results_verification.json", verified=True, episode_count=5,
                  evaluated_trajectory_count=8, initial_complete_counts=self.counts)
        with self.assertRaisesRegex(RuntimeError, "verification/counts"):
            subject.validate_stage("verify", None, self.root, self.counts)

    def test_child_uses_current_interpreter_and_explicit_generation(self):
        command = subject.child_command("evaluate", 1)
        self.assertEqual(command[0], subject.sys.executable)
        self.assertEqual(command[-2:], ["--generation", "1"])
        self.assertIn("-B", command)

    def test_free_space_guard_rejects_insufficient_capacity(self):
        with patch.object(subject.shutil, "disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaisesRegex(RuntimeError, "Less than 1 GiB"):
                subject.require_free_space(self.root)

    def test_child_installs_hook_before_module_execution(self):
        # No torch/numpy/Fortran dependency: use an inert fake simulator module.
        import types
        fake = types.SimpleNamespace(__file__=str(self.root / "history_mlp/simulator.py"))
        package = types.ModuleType("history_mlp")
        package.simulator = fake
        for stage, generation in subject.STAGES:
            with patch.dict(subject.sys.modules, {"history_mlp": package}), \
                    patch.object(subject, "verify_sources"), \
                    patch.object(subject.runpy, "run_module") as execute, \
                    patch.object(subject.sys, "argv", []):
                subject.run_child(self.root, stage, generation)
                self.assertIs(fake._link_or_copy, subject.storage.resource_symlink)
                expected = "orbit_policy.verify_saved" if stage == "verify" else "orbit_policy"
                self.assertEqual(execute.call_args.args[0], expected)


if __name__ == "__main__":
    unittest.main()
