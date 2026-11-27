"""Phase 2 tests. Mock workers and fake Git repositories only in temporary storage."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.config import ExperimentConfig, load_config
from experiments.result_manager import ConflictError, ResultManager, ValidationError
from experiments.run_experiments import (ProcessOutcome, dry_run, execute_process, main,
                                         planned_argv, run_mock, schedule, verify_source)

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "experiments" / "experiment_config.example.json"


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="robep-phase2-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "MOCK-workspace"
        self.config = load_config(EXAMPLE)

    def config_with(self, **changes):
        data = json.loads(json.dumps(self.config.values))
        data.update(changes)
        return ExperimentConfig.from_mapping(data, EXAMPLE.parent)

    def fake_source(self, repository, sha):
        return {"repository": str(repository), "source_sha": sha, "repo_head": "a" * 40}

    def run_mock(self, **kwargs):
        return run_mock(self.config, self.workspace, source_verifier=self.fake_source, **kwargs)

    def manager(self):
        return ResultManager(self.workspace / "results")

    def test_exact_30_specifications(self):
        self.assertEqual(len(schedule(self.config)), 30)
        self.assertEqual(len({s.identity for s in schedule(self.config)}), 30)

    def test_order_seed_branch(self):
        self.assertEqual([(s.seed, s.branch) for s in schedule(self.config)],
                         [(s, b) for s in range(15) for b in ("base", "bigru")])

    def test_bigru_flag_only(self):
        for spec in schedule(self.config):
            self.assertEqual("--use_region_gru" in planned_argv(spec), spec.branch == "bigru")

    def test_planned_cli(self):
        for spec in schedule(self.config):
            argv = planned_argv(spec)
            self.assertEqual(argv[:5], [sys.executable, "-u", "main.py", "--mode", "train"])
            self.assertIn("--val", argv)
            for flag, value in (("--k_list", "7"), ("--radii", "18"), ("--seed", str(spec.seed))):
                self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_environment_reaches_child_and_log(self):
        self.run_mock(max_runs=1)
        record = self.manager().scan().completed[("base", 0)]
        log = Path(record["log_path"]).read_text(encoding="utf-8")
        for text in ('"PYTHONHASHSEED": "0"', '"OMP_NUM_THREADS": "4"',
                     '"MKL_NUM_THREADS": "4"', '"CUDA_VISIBLE_DEVICES": ""', "MOCK stderr"):
            self.assertIn(text, log)

    def test_configurable_n(self):
        self.config = self.config_with(n_antigens=417)
        self.run_mock(max_runs=1)
        self.assertEqual(self.manager().scan().completed[("base", 0)]["n_antigens"], 417)

    def test_invalid_configurations(self):
        invalid = [{"seeds": list(range(16))}, {"seeds": [False] + list(range(1, 15))},
                   {"branches": ["bigru", "base"]}, {"radius": 20}, {"k": 8},
                   {"device_id": True}, {"execution_policy": "parallel"},
                   {"n_antigens": 0}, {"patch_hash": "unverified"}, {"retry_void": 1},
                   {"timeout_sec": 0}, {"expected_cpu_threads": 12},
                   {"source_sha": "a" * 40}, {"unknown": 1}]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.config_with(**changes)

    def test_unresolved_allowed_and_listed(self):
        output = dry_run(self.config)
        for name in ("patch_hash", "n_antigens", "val_split_fp_by_seed.0", "paths.data"):
            self.assertIn(name, output["unresolved"])
        self.assertTrue(output["blockers"])

    def test_dry_run_no_subprocess_or_model(self):
        with patch("subprocess.Popen", side_effect=AssertionError("no subprocess")), \
             patch("subprocess.run", side_effect=AssertionError("no subprocess")):
            output = dry_run(self.config)
            self.assertEqual(len(output["runs"]), 30)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("bce", sys.modules)
        self.assertFalse(self.workspace.exists())

    def test_real_mode_locked_before_config_load(self):
        stderr = io.StringIO()
        with patch("subprocess.Popen", side_effect=AssertionError("no worker")), redirect_stderr(stderr):
            code = main(["--mode", "real", "--config", "DOES_NOT_EXIST.json"])
        self.assertEqual(code, 2)
        self.assertIn("REAL MODE LOCKED", stderr.getvalue())

    def test_mock_success(self):
        output = self.run_mock(max_runs=1)
        self.assertEqual((output["attempted"], output["completed"], output["failed"]), (1, 1, 0))
        record = self.manager().scan().completed[("base", 0)]
        self.assertEqual(record["artifact_kind"], "MOCK")
        self.assertEqual(record["torch_version"], "MOCK-no-torch")

    def test_mock_failure(self):
        output = self.run_mock(behaviors={"base_seed00": "failure"})
        self.assertEqual(output["state"], "failed")
        self.assertEqual(output["attempted"], 1)
        self.assertIn(("base", 0), self.manager().scan().voided)

    def test_timeout_cleanup(self):
        self.config = self.config_with(timeout_sec=0.3)
        output = self.run_mock(behaviors={"base_seed00": "timeout"})
        self.assertEqual(output["state"], "failed")
        reason = self.manager().scan().voided[("base", 0)]["void_reason"]
        self.assertIn("timeout", reason)
        state = json.loads((self.workspace / "state" / "base_seed00.json").read_text())
        self.assertIsNotNone(state["returncode"])

    def test_zero_exit_missing_payload(self):
        self.run_mock(behaviors={"base_seed00": "missing"})
        self.assertFalse(self.manager().scan().completed)
        self.assertIn("missing", self.manager().scan().voided[("base", 0)]["void_reason"])

    def test_invalid_json_payload(self):
        self.run_mock(behaviors={"base_seed00": "invalid_json"})
        self.assertFalse(self.manager().scan().completed)
        self.assertTrue(self.manager().scan().voided)

    def test_wrong_parameters(self):
        self.run_mock(behaviors={"base_seed00": "wrong_params"})
        self.assertIn("n_params", self.manager().scan().voided[("base", 0)]["void_reason"])

    def test_wrong_actual_fingerprint(self):
        self.run_mock(behaviors={"base_seed00": "wrong_fingerprint"})
        self.assertIn("val_split_fp", self.manager().scan().voided[("base", 0)]["void_reason"])

    def test_resume_skips_valid_success(self):
        self.run_mock(max_runs=1)
        original = (self.workspace / "results/runs/base_seed00.json").read_bytes()
        output = self.run_mock(max_runs=1)
        self.assertEqual((output["skipped"], output["attempted"], output["completed"]), (1, 1, 2))
        self.assertEqual(original, (self.workspace / "results/runs/base_seed00.json").read_bytes())

    def test_corrupt_record_not_skipped_or_overwritten(self):
        self.run_mock(max_runs=1)
        path = self.workspace / "results/runs/base_seed00.json"
        path.write_text("MOCK corrupt")
        with self.assertRaises(ConflictError):
            self.run_mock(max_runs=1)
        self.assertEqual(path.read_text(), "MOCK corrupt")
        self.assertFalse((self.workspace / "results/runs.jsonl").exists())

    def test_void_retry_explicit_evidence(self):
        self.run_mock(behaviors={"base_seed00": "failure"})
        before = (self.workspace / "results/runs/base_seed00.json").read_bytes()
        output = self.run_mock(max_runs=1)
        self.assertEqual((output["state"], output["attempted"]), ("retry_required", 0))
        output = self.run_mock(max_runs=1, retry_void=True)
        self.assertEqual(output["completed"], 1)
        archives = (self.workspace / "results/history").glob("*.archive")
        self.assertIn(before, [p.read_bytes() for p in archives])

    def test_repeated_failed_retry_preserves_each_attempt(self):
        self.run_mock(behaviors={"base_seed00": "failure"})
        self.run_mock(behaviors={"base_seed00": "missing"}, retry_void=True)
        states = list((self.workspace / "artifacts").glob("*/state.json"))
        self.assertEqual(len(states), 2)
        self.assertTrue(all(json.loads(p.read_text())["phase"] == "failed" for p in states))
        self.assertTrue(list((self.workspace / "results/history").glob("base_seed00.json.*.archive")))

    def test_partial_jsonl_updates_after_each_run(self):
        self.run_mock(max_runs=1)
        path = self.workspace / "results/runs.jsonl"
        self.assertEqual(len(path.read_text().splitlines()), 1)
        self.run_mock(max_runs=1)
        self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_partial_report_rejected(self):
        self.run_mock(max_runs=2)
        with self.assertRaises(ValidationError):
            self.manager().require_report()

    def test_full_30_mock_runs(self):
        output = self.run_mock()
        self.assertEqual((output["state"], output["completed"], output["attempted"]), ("complete", 30, 30))
        self.assertTrue(self.manager().scan().complete)
        self.assertEqual(len(self.manager().require_report().read_text().splitlines()), 30)
        resumed = self.run_mock()
        self.assertEqual((resumed["attempted"], resumed["skipped"]), (0, 30))

    def test_mock_cannot_write_in_repository(self):
        for path in (REPO / "results", REPO / "MOCK", REPO.parent):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                run_mock(self.config, path, source_verifier=self.fake_source)

    def test_real_paths_in_config_not_used_for_mock(self):
        paths = {**self.config.values["paths"], "results": str(REPO / "results"),
                 "state": str(REPO / "state"), "artifacts": str(REPO / "artifacts")}
        self.config = self.config_with(paths=paths)
        output = self.run_mock(max_runs=1)
        self.assertEqual(output["completed"], 1)
        for record in self.manager().scan().completed.values():
            self.assertTrue(Path(record["log_path"]).is_relative_to(self.workspace))

    def test_interrupted_worker_then_resume(self):
        output = self.run_mock(behaviors={"base_seed00": "interrupt"})
        self.assertEqual(output["state"], "interrupted")
        output = self.run_mock(max_runs=1, retry_void=True)
        self.assertEqual(output["completed"], 1)

    def test_parent_interrupt_state(self):
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt()
        output = self.run_mock(executor=interrupted)
        self.assertEqual(output["state"], "interrupted")
        self.assertTrue(self.manager().scan().voided)

    def test_train_complete_is_not_success_and_no_auto_eval(self):
        output = self.run_mock(max_runs=1, behaviors={"base_seed00": "train_complete"})
        self.assertEqual((output["completed"], output["train_complete"]), (0, 1))
        output = self.run_mock(max_runs=0)
        self.assertEqual((output["attempted"], output["train_complete"]), (0, 1))
        self.assertEqual(len(self.manager().scan().pending), 30)

    def test_configuration_change_conflict(self):
        self.run_mock(max_runs=1)
        self.config = self.config_with(n_antigens=420)
        with self.assertRaises(ConflictError):
            self.run_mock(max_runs=1)

    def test_resume_artifact_hook(self):
        self.run_mock(max_runs=1)
        with self.assertRaises(ConflictError):
            self.run_mock(max_runs=1, resume_validator=lambda record, root: False)

    def test_stale_running_attempt_requires_retry(self):
        self.run_mock(max_runs=1, behaviors={"base_seed00": "train_complete"})
        path = self.workspace / "state/base_seed00.json"
        state = json.loads(path.read_text())
        state["phase"] = "running"
        path.write_text(json.dumps(state))
        output = self.run_mock(max_runs=1)
        self.assertEqual(output["state"], "retry_required")
        self.assertIn("stale", self.manager().scan().voided[("base", 0)]["void_reason"])
        output = self.run_mock(max_runs=1, retry_void=True)
        self.assertEqual(output["completed"], 1)

    def test_large_stdout_no_pipe_deadlock(self):
        path = self.root / "MOCK_large.log"
        outcome = execute_process([sys.executable, "-c", "import sys;print('MOCK'*100000);sys.stderr.write('MOCK STDERR')"],
                                  environment=dict(os.environ), cwd=self.root, log_path=path, timeout=10)
        self.assertEqual(outcome.returncode, 0)
        self.assertGreater(path.stat().st_size, 400000)

    def test_cli_dry_output(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["--config", str(EXAMPLE), "--mode", "dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(output.getvalue())["runs"]), 30)

    def test_corrupt_attempt_metadata_blocks_resume(self):
        self.run_mock(max_runs=1, behaviors={"base_seed00": "train_complete"})
        path = self.workspace / "state/base_seed00.json"
        state = json.loads(path.read_text())
        state.update(phase="running", attempt_id="../../outside")
        path.write_text(json.dumps(state))
        with self.assertRaises(ConflictError):
            self.run_mock(max_runs=1)

    def test_profile_tampering_blocks_resume(self):
        self.run_mock(max_runs=1)
        path = self.workspace / "MOCK_MANIFEST.json"
        manifest = json.loads(path.read_text())
        manifest["profile"]["patch_hash"] = "0" * 12
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ConflictError):
            self.run_mock(max_runs=1)

    def test_process_keyboard_interrupt_cleanup(self):
        real_wait = subprocess.Popen.wait
        seen = []

        def interrupt_first_wait(process, *args, **kwargs):
            if not seen:
                seen.append(process)
                raise KeyboardInterrupt()
            return real_wait(process, *args, **kwargs)

        with patch.object(subprocess.Popen, "wait", interrupt_first_wait):
            outcome = execute_process([sys.executable, "-c", "import time;time.sleep(300)"],
                                      environment=dict(os.environ), cwd=self.root,
                                      log_path=self.root / "MOCK_interrupt.log", timeout=10)
        self.assertEqual(outcome.state, "interrupted")
        self.assertIsNotNone(seen[0].poll())


class SourceVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="robep-fake-git-")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        (self.repo / "src").mkdir()
        (self.repo / "main.py").write_text("# MOCK main\n")
        (self.repo / "src/model.py").write_text("# MOCK model\n")
        self.git("init")
        self.git("add", "main.py", "src/model.py")
        self.git("-c", "user.name=MOCK", "-c", "user.email=mock@example.invalid", "commit", "-m", "MOCK")
        self.sha = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True,
                              text=True, check=True).stdout

    def test_clean_source(self):
        self.assertEqual(verify_source(self.repo, self.sha)["repo_head"], self.sha)

    def test_unstaged_changes(self):
        (self.repo / "main.py").write_text("# MOCK changed\n")
        with self.assertRaises(ValidationError):
            verify_source(self.repo, self.sha)

    def test_staged_changes(self):
        (self.repo / "src/model.py").write_text("# MOCK changed\n")
        self.git("add", "src/model.py")
        with self.assertRaises(ValidationError):
            verify_source(self.repo, self.sha)

    def test_committed_source_drift(self):
        (self.repo / "main.py").write_text("# MOCK changed\n")
        self.git("add", "main.py")
        self.git("-c", "user.name=MOCK", "-c", "user.email=mock@example.invalid", "commit", "-m", "MOCK drift")
        with self.assertRaises(ValidationError):
            verify_source(self.repo, self.sha)

    def test_ignored_untracked_source(self):
        (self.repo / ".gitignore").write_text("*\n")
        (self.repo / "src/new.py").write_text("# MOCK untracked\n")
        with self.assertRaises(ValidationError):
            verify_source(self.repo, self.sha)

    def test_unknown_sha(self):
        with self.assertRaises(ValidationError):
            verify_source(self.repo, "0" * 40)


if __name__ == "__main__":
    unittest.main()
