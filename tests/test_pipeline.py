"""Phase 5 acceptance: real stdlib subprocesses, entirely synthetic scientific inputs."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from experiments.config import ExperimentConfig, load_config
from experiments.pipeline import (PRODUCTION_REQUIREMENTS, production_plan, restore_workspace, run_e2e,
                                  run_production, status)
from experiments.result_manager import ResultManager, ValidationError, _encode
from experiments.run_experiments import RealExecutionLocked
from experiments import fixtures

REPO = Path(__file__).resolve().parents[1]


class PipelineAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="robep-phase5-acceptance-")
        cls.root = Path(cls.temp.name)
        cls.config = load_config(REPO / "experiments/experiment_config.example.json")
        cls.training = cls.root / "training-session"
        # A retry authorization must survive a session boundary before final eval.
        failed = run_e2e(cls.config, cls.training, max_steps=1, behaviors={"base_seed00": "params"})
        if failed["state"] != "failed": raise AssertionError(failed)
        result = run_e2e(cls.config, cls.training, max_steps=30, retry_void=True)
        if result["train_complete"] != 30:
            raise AssertionError(result)
    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()
    def workspace(self, name): return self.root / (self._testMethodName + name)
    def restored(self, name="copy"):
        target = self.workspace(name)
        restore_workspace(self.training, target)
        return target

    def test_full_30_pipeline_and_success_resume(self):
        target = self.restored()
        result = run_e2e(self.config, target)
        self.assertEqual((result["state"], result["completed"], result["steps"]), ("complete", 30, 30), result)
        manager = ResultManager(target / "results")
        records = manager.scan().completed
        self.assertTrue(list((target / "results/history").glob("base_seed00.json.*.archive")))
        self.assertEqual(set(records), {(b,s) for s in range(15) for b in ("base", "bigru")})
        self.assertEqual(len(manager.require_report().read_text().splitlines()), 30)
        self.assertEqual(len(list((target / "results/runs").glob("*.json"))), 30)
        events = fixtures.read(target / "events.json")["events"]
        before_eval = next(i for i,e in enumerate(events) if e["event"] == "success")
        barriers = [e for e in events[:before_eval] if e["event"] == "all_checkpoints_locked"]
        self.assertEqual(len(barriers[-1]["checkpoints"]), 30)
        counts = [e["count"] for e in events if e["event"] == "collector" and e["count"]]
        self.assertEqual(counts, list(range(1,31)))
        for (branch, seed), record in records.items():
            completion = fixtures.read(record["completion_path"])
            self.assertTrue(all(g["status"] == "PASS" for g in completion["guards"].values()))
            resource = fixtures.read(record["resource_evidence_path"])
            self.assertEqual(resource["attempt_id"], record["attempt_id"])
            self.assertEqual(resource["phases"]["train"]["root_pid"], completion["worker_pid"])
            evaluation = fixtures.read(record["protein_predictions_path"])
            self.assertEqual((evaluation["split"], evaluation["k"], evaluation["checkpoint_hash"]),
                             ("test", 7, record["checkpoint_hash"]))
            self.assertNotEqual(record["auprc"], .123)  # fake validation metric must not be final metric
            self.assertEqual(record["val_split_fp"], records[("base",seed)]["val_split_fp"])
        self.assertNotEqual(records[("base",0)]["val_split_fp"], records[("base",1)]["val_split_fp"])
        before = {p.name: p.read_bytes() for p in (target / "results/runs").glob("*.json")}
        resumed = run_e2e(self.config, target)
        self.assertEqual((resumed["steps"], resumed["skipped"]), (0, 30))
        self.assertEqual(before, {p.name: p.read_bytes() for p in (target / "results/runs").glob("*.json")})
        # Restore successful records into another session; original files are not required.
        restored = self.workspace("restored-success")
        restore_workspace(target, restored)
        renamed = target.with_name(target.name + "-offline")
        target.rename(renamed)
        self.assertEqual(run_e2e(self.config, restored)["skipped"], 30)

    def test_partial_train_restore_and_resume_at_eval(self):
        original = self.workspace("first")
        result = run_e2e(self.config, original, max_steps=2)
        self.assertEqual((result["completed"], result["train_complete"]), (0,2))
        attempt_ids = {p.name: fixtures.read(p)["attempt_id"] for p in (original / "state").glob("*_seed*.json")}
        target = self.workspace("second")
        restore_workspace(original, target)
        result = run_e2e(self.config, target, max_steps=1)
        self.assertEqual(result["train_complete"], 3)
        for name, value in attempt_ids.items(): self.assertEqual(fixtures.read(target / "state" / name)["attempt_id"], value)

    def test_train_failures_and_explicit_retry_preserve_evidence(self):
        for behavior in ("guard_fail", "guard_unverified", "cache_invalid", "params", "fingerprint",
                         "exit", "interrupt", "checkpoint_missing", "checkpoint_hash", "monitor_failure", "timeout"):
            with self.subTest(behavior=behavior):
                target = self.workspace(behavior)
                result = run_e2e(self.config, target, max_steps=1, behaviors={"base_seed00": behavior},
                                 worker_timeout=.25 if behavior == "timeout" else None)
                self.assertEqual(result["state"], "failed", result)
                old_state = fixtures.read(target / "state/base_seed00.json")
                if behavior == "fingerprint":
                    completion = fixtures.read(target / old_state["attempt_id"] / "completion.json")
                    self.assertIn("actual fingerprint mismatch", completion["guards"]["fingerprint"]["failure_reason"])
                files = {str(p.relative_to(target)): p.read_bytes() for p in target.glob(old_state["attempt_id"] + "/**/*") if p.is_file()}
                self.assertEqual(run_e2e(self.config, target, max_steps=1)["state"], "retry_required")
                retry = run_e2e(self.config, target, max_steps=1, retry_void=True)
                self.assertEqual(retry["train_complete"], 1, retry)
                for name, value in files.items(): self.assertEqual((target/name).read_bytes(), value)

    def test_eval_failures_resume_checkpoint_without_retraining(self):
        for behavior in ("predictions_missing", "predictions_incomplete", "resource_missing", "finalizer_reject", "validation_metric"):
            with self.subTest(behavior=behavior):
                target = self.restored(behavior)
                original_state = fixtures.read(target / "state/base_seed00.json")
                result = run_e2e(self.config, target, max_steps=1, behaviors={"base_seed00": behavior})
                self.assertEqual(result["state"], "failed", result)
                failed = fixtures.read(target / "state/base_seed00.json")
                self.assertEqual(failed["attempt_id"], original_state["attempt_id"])
                self.assertEqual(run_e2e(self.config, target)["state"], "retry_required")
                result = run_e2e(self.config, target, max_steps=1, retry_void=True)
                self.assertEqual(result["completed"], 1, result)
                final = fixtures.read(target / "state/base_seed00.json")
                self.assertEqual(final["attempt_id"], original_state["attempt_id"])
                self.assertNotEqual(final["evaluation_dir"], failed["evaluation_dir"])
                self.assertTrue((target / failed["attempt_id"] / failed["evaluation_dir"]).exists())

    def test_collector_failure_retains_success_and_resume(self):
        target = self.restored()
        broken = self.workspace("collector.py")
        broken.write_text("raise SystemExit(2)\n")
        result = run_e2e(self.config, target, max_steps=1, collector=broken)
        # Empty snapshot does not invoke legacy collector; failure occurs after first success.
        self.assertEqual((result["state"], result["completed"]), ("collector_error", 1))
        result = run_e2e(self.config, target, max_steps=0)
        self.assertEqual((result["skipped"], result["completed"]), (1,1))
        self.assertEqual(len((target / "results/runs.jsonl").read_text().splitlines()), 1)

    def test_artifact_and_state_tampering_fail_closed(self):
        for kind in ("checkpoint", "state", "missing_resource"):
            with self.subTest(kind=kind):
                target = self.restored(kind)
                state_path = target / "state/base_seed00.json"
                state = fixtures.read(state_path)
                if kind == "checkpoint": (target/state["attempt_id"]/"model/best_auprc_model.bin").write_bytes(b"tampered")
                elif kind == "state": state_path.write_text("broken")
                else: (target/state["attempt_id"]/"train_resources.json").unlink()
                with self.assertRaisesRegex(ValidationError, "tampering"):
                    run_e2e(self.config, target)
                with self.assertRaisesRegex(ValidationError, "tampering"):
                    restore_workspace(target, self.workspace(kind+"-bad-restore"))

    def test_workspace_isolation(self):
        with self.assertRaises(ValidationError): run_e2e(self.config, REPO / "results", max_steps=0)
        self.assertFalse((REPO / "results/runs").exists())

    def test_production_plan_injection_and_fixture_approval_rejection(self):
        bindings = {k: Mock(side_effect=AssertionError("must not execute production")) for k in
                    ("adapter", "executor", "monitor", "checkpoint_validator", "resource_validator", "result_manager")}
        bindings["source_verifier"] = Mock(return_value={"source_sha": self.config.values["source_sha"]})
        evidence = {k: {"scope": "fixture-only", "status": "approved-fixture"} for k in PRODUCTION_REQUIREMENTS}
        plan = production_plan(self.config, evidence, bindings=bindings)
        self.assertFalse(plan["executable"])
        self.assertTrue(set(PRODUCTION_REQUIREMENTS) <= set(plan["blockers"]))
        with self.assertRaisesRegex(RealExecutionLocked, "PHASE5_REAL_LOCKED"):
            run_production(self.config, evidence, bindings=bindings)
        for key, callback in bindings.items():
            if key != "source_verifier": callback.assert_not_called()

    def test_complete_declared_production_evidence_still_locked(self):
        data = copy.deepcopy(fixtures.read(self.training / "MOCK_config.json"))
        data["paths"]["repository"] = str(REPO)
        data["monitor"].update(resource_policy="approved-production", duration_policy="approved-production")
        config = ExperimentConfig.from_mapping(data, self.training)
        digest = hashlib.sha256(_encode(config.values)).hexdigest()
        evidence = {k: {"scope": "production", "status": "approved", "approval_id": "MOCK-DI-NOT-SCIENCE",
                       "configuration_hash": digest, "source_sha": config.values["source_sha"]}
                    for k in PRODUCTION_REQUIREMENTS}
        plan = production_plan(config, evidence)
        self.assertFalse(plan["executable"])
        with self.assertRaises(RealExecutionLocked): run_production(config, evidence)
