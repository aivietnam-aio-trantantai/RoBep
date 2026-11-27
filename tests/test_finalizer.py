"""All finalization records and model/resource fixtures live outside the real repo."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from test_preflight import Fixture, REPO
from test_worker import FakeAdapter, request_for, predictions
from test_monitor import FakeNvml, FakePsutil
from experiments.config import ExperimentConfig
from experiments.finalizer import finalize_fixture, identity, validate_finalized_artifacts
from experiments.monitor import MIB, NvmlBackend, PsutilBackend, ResourceMonitor
from experiments.result_manager import ResultManager, ValidationError, _encode, _loads
from experiments.run_experiments import ProcessOutcome, main as runner_main
from experiments.worker import run_worker


class FinalizerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="robep-phase4-final-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.f = Fixture(self.root)
        self.f.config.values["monitor"] = dict(interval_sec=1.0, resource_policy="approved-fixture",
            duration_policy="approved-fixture", gpu_uuid="GPU-A", required=["ram", "vram", "duration"])
        self.request = request_for(self.f)
        self.request["policies"]["finalize"] = "approved-fixture"
        self.request["expected_repo_head"] = "d" * 40
        self.request["manifest"]["test_labels"] = {"z_Z": [0, 1]}
        self.adapter = FakeAdapter(self.f)
        def preflight(config, manifest):
            rows = self.f.preflight(config, manifest)
            rows["source"]["observed"]["repo_head"] = "d" * 40
            return rows
        self.completion = run_worker(self.request, self.adapter, preflight_runner=preflight)
        self.assertEqual(self.completion["phase"], "train_complete", self.completion)
        self.completion["worker_pid"] = 10  # simulated process identity in FakePsutil
        self.completion_path = self.root / "completion.json"
        self.completion_path.write_bytes(_encode(self.completion))
        self.evaluation = {"artifact_kind": "MOCK_PHASE4", **identity(self.request, "final_eval"),
            "status": "complete", "worker_pid": 10, "source_sha": self.f.config.values["source_sha"], "gpu_uuid": "GPU-A",
            "split": "test", "radius": 18.0, "k": 7,
            "checkpoint_path": self.completion["checkpoint"]["path"],
            "checkpoint_hash": self.completion["checkpoint"]["sha256"], "result": predictions()}
        self.evaluation_path = self.root / "evaluation.json"
        self.evaluation_path.write_bytes(_encode(self.evaluation))
        self.resources = {}
        for phase, rss, vram, offset, duration in (("train", 15, 20, 0, 2), ("final_eval", 30, 10, 10, 3)):
            api, gpu_api = FakePsutil(), FakeNvml()
            api.rows[10]["rss"] = rss*MIB
            gpu_api.compute = [(10, vram*MIB)]; gpu_api.graphics = []
            ticks = iter([offset, offset+.1, offset+duration])
            walls = iter([f"2026-11-26T00:00:{offset:02d}+07:00",
                          f"2026-11-26T00:00:{offset+duration:02d}+07:00"])
            path = self.root / f"{phase}_resource.json"
            m = ResourceMonitor(identity(self.request, phase), kind="MOCK_PHASE4",
                ram_factory=lambda api=api: PsutilBackend(api),
                gpu_factory=lambda gpu_api=gpu_api: NvmlBackend(logical_id=0, visible_devices="GPU-A", expected_uuid="GPU-A", api=gpu_api),
                monotonic=lambda: next(ticks), wall_clock=lambda: next(walls), output_path=path)
            m.begin(); m.start(10); m.finish(ProcessOutcome("exited", 0))
            self.resources[phase] = path
        self.log = self.root / "worker.log"
        self.log.write_text("MOCK logs, never metric source")
        self.manager = ResultManager(self.root / "results")

    def finalize(self, **kwargs):
        args = dict(evaluation_path=self.evaluation_path, resource_paths=self.resources,
                    model=self.adapter.model, checkpoint_reader=self.adapter.read_checkpoint,
                    log_path=self.log, manager=self.manager)
        args.update(kwargs)
        return finalize_fixture(self.request, self.completion_path, **args)

    def change_resource(self, field, value, phase="train"):
        path = self.resources[phase]
        data = _loads(path.read_text())
        data[field] = value
        path.write_bytes(_encode(data))

    def test_complete_fixture_finalizes(self):
        result = self.finalize()
        self.assertEqual(result["phase"], "success")
        record = self.manager.scan().completed[("base", 0)]
        self.assertEqual(record["artifact_kind"], "MOCK_PHASE4")
        self.assertEqual(record["auprc"], 1.0)
        self.assertEqual(record["n_antigens"], 3)
    def test_two_phase_max_and_duration_sum_excludes_gap(self):
        record = self.finalize()["record"]
        self.assertEqual((record["peak_ram_mib"], record["peak_vram_mib"], record["duration_sec"]), (30, 20, 5))
        self.assertEqual((record["train_duration_sec"], record["eval_duration_sec"]), (2, 3))
    def test_train_complete_not_success(self):
        result = self.finalize(evaluation_path=None)
        self.assertEqual(result["phase"], "train_complete")
        self.assertFalse(self.manager.scan().completed)
    def test_eval_missing(self):
        self.evaluation_path.unlink()
        with self.assertRaises(ValidationError): self.finalize()
    def test_checkpoint_hash_mismatch(self):
        Path(self.completion["checkpoint"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValidationError, "hash"): self.finalize()
    def test_fail_or_unverified_guard(self):
        for status in ("FAIL", "UNVERIFIED"):
            self.completion["guards"]["model"]["status"] = status
            self.completion_path.write_bytes(_encode(self.completion))
            with self.assertRaisesRegex(ValidationError, "guards"): self.finalize()
    def test_wrong_attempt(self):
        self.change_resource("attempt_id", "MOCK_another")
        with self.assertRaisesRegex(ValidationError, "attempt_id"): self.finalize()
    def test_wrong_seed(self):
        self.change_resource("seed", 1)
        with self.assertRaisesRegex(ValidationError, "seed"): self.finalize()
    def test_wrong_branch(self):
        self.change_resource("branch", "bigru")
        with self.assertRaisesRegex(ValidationError, "branch"): self.finalize()
    def test_wrong_phase(self):
        self.change_resource("phase", "train", phase="final_eval")
        with self.assertRaisesRegex(ValidationError, "phase"): self.finalize()
    def test_wrong_worker_pid(self):
        self.change_resource("root_pid", 999)
        with self.assertRaisesRegex(ValidationError, "worker PID"): self.finalize()
    def test_resource_missing(self):
        for key in ("peak_ram_mib", "peak_vram_mib"):
            original = self.resources["train"].read_bytes()
            self.change_resource(key, None)
            with self.subTest(key=key), self.assertRaises(ValidationError): self.finalize()
            self.resources["train"].write_bytes(original)
    def test_resource_unavailable(self):
        self.change_resource("measurement_status", "unavailable")
        with self.assertRaisesRegex(ValidationError, "unavailable"): self.finalize()
    def test_no_samples(self):
        self.change_resource("samples", [])
        with self.assertRaisesRegex(ValidationError, "samples"): self.finalize()
    def test_wrong_gpu_identity(self):
        self.change_resource("gpu", {"uuid": "GPU-B", "name": "MOCK GPU", "index": 1})
        with self.assertRaisesRegex(ValidationError, "GPU"): self.finalize()
    def test_process_failure_blocks(self):
        self.change_resource("process_outcome", {"state": "exited", "returncode": 7})
        with self.assertRaisesRegex(ValidationError, "exit"): self.finalize()
    def test_bad_duration(self):
        self.change_resource("duration_sec", 999)
        with self.assertRaisesRegex(ValidationError, "duration"): self.finalize()
    def test_resource_wrong_config(self):
        self.change_resource("configuration_hash", "f"*64)
        with self.assertRaisesRegex(ValidationError, "configuration_hash"): self.finalize()
    def test_eval_validation_metric_rejected(self):
        self.evaluation["split"] = "val"
        self.evaluation_path.write_bytes(_encode(self.evaluation))
        with self.assertRaisesRegex(ValidationError, "eval provenance"): self.finalize()
    def test_eval_wrong_checkpoint(self):
        self.evaluation["checkpoint_hash"] = "f"*64
        self.evaluation_path.write_bytes(_encode(self.evaluation))
        with self.assertRaisesRegex(ValidationError, "eval provenance"): self.finalize()
    def test_predictions_invalid(self):
        self.evaluation["result"]["protein_results"][0]["predicted_probabilities"] = []
        self.evaluation_path.write_bytes(_encode(self.evaluation))
        with self.assertRaises(ValidationError): self.finalize()
    def test_source_provenance(self):
        self.completion["preflight"]["source"]["observed"]["source_sha"] = "a"*40
        self.completion_path.write_bytes(_encode(self.completion))
        with self.assertRaisesRegex(ValidationError, "source provenance"): self.finalize()
    def test_unapproved_policy(self):
        self.request["policies"]["finalize"] = None
        with self.assertRaisesRegex(ValidationError, "policy"): self.finalize()
    def test_measurement_policy_unresolved(self):
        self.request["config"]["monitor"]["resource_policy"] = "proposal"
        self.request["configuration_hash"] = hashlib.sha256(_encode(self.request["config"])).hexdigest()
        with self.assertRaisesRegex(ValidationError, "approval"): self.finalize()
    def test_measured_resources_cannot_publish_real_success(self):
        self.change_resource("kind", "MEASURED")
        with self.assertRaisesRegex(ValidationError, "MOCK_PHASE4"): self.finalize()
    def test_real_kind_locked(self):
        self.request["kind"] = "REAL"
        with self.assertRaisesRegex(ValidationError, "LOCKED"): self.finalize()
    def test_mock_cannot_write_official_results(self):
        with self.assertRaisesRegex(ValidationError, "outside workspace"):
            self.finalize(manager=ResultManager(REPO / "results"))
        self.assertFalse((REPO / "results/runs").exists())
    def test_collector_resume_and_idempotence(self):
        record = self.finalize()["record"]
        self.assertTrue(validate_finalized_artifacts(record, self.root))
        collection = self.manager.collect(REPO / "results/collect.py")
        self.assertEqual(collection.state, "partial")
        self.assertEqual(self.finalize()["record"], record)
        self.assertEqual(len(self.manager.scan().completed), 1)
    def test_resume_tampered_artifact(self):
        record = self.finalize()["record"]
        self.evaluation_path.write_text("{}")
        self.assertFalse(validate_finalized_artifacts(record, self.root))
    def test_resource_unrelated_pid(self):
        path = self.resources["train"]
        data = _loads(path.read_text())
        data["samples"][0]["vram_by_pid"]["999"] = 1
        path.write_bytes(_encode(data))
        with self.assertRaisesRegex(ValidationError, "unrelated"): self.finalize()
    def test_resource_peak_cannot_be_fabricated(self):
        self.change_resource("peak_ram_mib", 999)
        with self.assertRaisesRegex(ValidationError, "peak mismatch"): self.finalize()
    def test_no_gpu_pid_observed_blocks_success(self):
        path = self.resources["train"]
        data = _loads(path.read_text())
        data["samples"][0].update(vram_by_pid={}, vram_bytes=0)
        data["peak_vram_mib"] = 0
        path.write_bytes(_encode(data))
        with self.assertRaisesRegex(ValidationError, "observed worker GPU"): self.finalize()
