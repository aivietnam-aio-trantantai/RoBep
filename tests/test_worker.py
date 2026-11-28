"""Worker fixtures use no torch, models, real datasets, GPU, or network."""
from contextlib import contextmanager
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_preflight import Fixture, REPO
from experiments.artifact_validator import (canonical_success, final_evaluation, lock_checkpoint,
    pooled_ap, safe_path, validate_checkpoint, validate_predictions)
from experiments.preflight import fingerprint, sha256_file
from experiments.result_manager import ResultManager, ValidationError, _encode
from experiments.run_experiments import launch_fixture_worker, record_fixture_completion, main as runner_main
from experiments.worker import (GUARDS, HOOKS, RoBepAdapter, evaluation_gate, load_only,
                                 main, run_worker)


class FakeLoader:
    def __init__(self, ids):
        self.dataset = [SimpleNamespace(pdb_id=p, chain_id=c) for p, c in ids]
        self.empty_batches = False
    def __len__(self):
        return int(bool(self.dataset) and not self.empty_batches)
    def __iter__(self):
        random.random()  # Verify probe restores RNG rather than consuming first batch.
        if not self.empty_batches:
            yield SimpleNamespace(num_graphs=len(self.dataset), num_nodes=len(self.dataset))


class FakeModel:
    def __init__(self, branch):
        self.use_region_gru = branch == "bigru"
        self.n_params = 5725239 if self.use_region_gru else 4758039
    def parameters(self):
        return [SimpleNamespace(numel=lambda: self.n_params)]
    def get_config(self):
        return {"use_region_gru": self.use_region_gru, "in_dim": 2560}
    def state_dict(self):
        return {"weight": SimpleNamespace(shape=(2, 3)), "bias": SimpleNamespace(shape=(2,))}


class FakeAdapter:
    fixture_only = True
    def __init__(self, fixture, branch="base", mutation=None):
        self.f, self.mutation = fixture, mutation
        self.created = self.trained = self.seed_calls = 0
        self.threads = 12
        self.model = FakeModel(branch)
        self.root = fixture.root
        self.torch = SimpleNamespace(set_num_threads=self.set_threads,
                                     get_num_threads=lambda: self.threads)
        class Dataset:
            def __init__(ds, split):
                ds.data_split, ds.radius = split, 18
                ds.cache_file = fixture.cache / "sphere_r18" / f"{split}_dataset_complete.h5"
                ds._load_cache()
            def _load_cache(ds): ds.data_list = [1]
            def _build_dataset(ds): raise AssertionError("build body must never execute")
            def _save_cache(ds): raise AssertionError("save body must never execute")
            def _save_cache_hdf5(ds): raise AssertionError("write body must never execute")
        self.dataset_class = Dataset
        self.evaluated = []
        def evaluate(**kwargs):
            self.evaluated.append(kwargs)
            return {"voted_metrics": {"mcc": 0.2}}
        self.trainer_module = SimpleNamespace(evaluate_model=evaluate)

    def set_threads(self, value): self.threads = value
    def import_source(self): self.threads = 12
    def parse_args(self, argv):
        return SimpleNamespace(mode="train", val="--val" in argv, k_list=[7], radii=[18],
            radius=18.0, seed=int(argv[argv.index("--seed") + 1]),
            device_id=int(argv[argv.index("--device_id") + 1]), use_region_gru="--use_region_gru" in argv)
    def set_seed(self, seed): self.seed_calls += 1
    @contextmanager
    def preserve_rng(self, loader):
        state = random.getstate()
        try: yield
        finally: random.setstate(state)

    def make_trainer(self, args):
        self.created += 1
        for split in ("train", "test"): self.dataset_class(split)
        trainer = SimpleNamespace(model=self.model, args=args,
            train_loader=FakeLoader([["a", "A"], ["b", "B"]]),
            val_loader=FakeLoader([["c", "C"]]), test_loader=FakeLoader([["z", "Z"]]))
        model_dir = self.root / args.timestamp / "model"
        model_dir.mkdir(parents=True)
        trainer.best_auprc_model_path = model_dir / "best_auprc_model.bin"
        def train():
            self.trained += 1
            self.trainer_module.evaluate_model(model_path=model_dir / "best_mcc_model.bin",
                radius=18.0, k=7, split="val", antigens=[("c", "C")], save_results=False)
            trainer.best_auprc_model_path.write_bytes(b"MOCK weights")
            for name in ("best_auprc_model.bin", "best_mcc_model.bin"):
                self.trainer_module.evaluate_model(model_path=model_dir / name, radius=18.0, k=7, split="test")
        trainer.train = train
        self.trainer = trainer
        if self.mutation: self.mutation(self, trainer)
        return trainer

    def read_checkpoint(self, path):
        return {"model_class": "RoBep", "config": self.model.get_config(), "model_state": self.model.state_dict()}


def request_for(fixture, branch="base", seed=0):
    values = copy.deepcopy(fixture.config.values)
    return {"kind": "MOCK_PHASE3", "approval_scope": "fixture-only",
            "branch": branch, "seed": seed, "attempt_id": f"MOCK_{branch}_{seed}",
            "config": values, "config_base": str(fixture.root),
            "configuration_hash": hashlib.sha256(_encode(values)).hexdigest(),
            "manifest": fixture.manifest, "workspace": str(fixture.root),
            "policies": {key: "approved-fixture" for key in HOOKS + ("train",)}}


def predictions():
    return {"probability_metrics": {"auprc": 1.0}, "protein_results": [
        {"pdb_id": "z", "chain_id": "Z", "num_residues": 2,
         "true_epitopes": [0, 1], "predicted_probabilities": [0.123456789012345, 0.912345678901234]}]}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="robep-phase3-worker-")
        self.addCleanup(temp.cleanup)
        self.f = Fixture(temp.name)
        self.request = request_for(self.f)
        self.adapter = FakeAdapter(self.f)

    def run_worker(self):
        return run_worker(self.request, self.adapter, preflight_runner=self.f.preflight)

    def fail_before_train(self, mutation, guard):
        self.adapter.mutation = mutation
        report = self.run_worker()
        self.assertEqual(report["phase"], "failed", report)
        self.assertEqual(self.adapter.trained, 0)
        self.assertEqual(report["guards"][guard]["status"], "FAIL", report)

    def test_success_train_complete_seven_guards_once(self):
        report = self.run_worker()
        self.assertEqual(report["phase"], "train_complete", report)
        self.assertEqual(set(report["guards"]), set(GUARDS))
        self.assertTrue(all(r["status"] == "PASS" for r in report["guards"].values()))
        self.assertEqual((self.adapter.created, self.adapter.trained, self.adapter.seed_calls), (1, 1, 1))
        self.assertNotIn("auprc", report)
        self.assertIsNone(report["final_eval"])
        self.assertFalse((self.f.root / "results/runs").exists())

    def test_bigru_actual_model(self):
        self.request = request_for(self.f, "bigru")
        self.adapter = FakeAdapter(self.f, "bigru")
        self.assertEqual(self.run_worker()["phase"], "train_complete")

    def test_empty_dataset_each_split(self):
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                self.adapter = FakeAdapter(self.f)
                self.request["attempt_id"] = f"MOCK_empty_{split}"
                self.fail_before_train(lambda a, t: getattr(t, f"{split}_loader").dataset.clear(), "dataset")

    def test_no_batches(self):
        self.fail_before_train(lambda a, t: setattr(t.train_loader, "empty_batches", True), "dataset")

    def test_actual_batch_absent_despite_length(self):
        class Broken(FakeLoader):
            def __len__(self): return 1
            def __iter__(self): return iter([])
        self.fail_before_train(lambda a, t: setattr(t, "train_loader", Broken([["a", "A"]])), "dataset")

    def test_threads_wrong(self):
        self.fail_before_train(lambda a, t: setattr(a, "threads", 12), "threads")

    def test_threads_rechecked_before_train(self):
        values = iter([2, 12])
        self.adapter.torch.get_num_threads = lambda: next(values)
        report = self.run_worker()
        self.assertEqual(report["guards"]["threads"]["status"], "FAIL")
        self.assertEqual(self.adapter.trained, 0)

    def test_build_attempt_in_constructor_blocks_train(self):
        self.adapter.dataset_class._load_cache = lambda instance: instance._build_dataset()
        report = self.run_worker()
        self.assertEqual(report["guards"]["load_only"]["status"], "FAIL")
        self.assertEqual(self.adapter.trained, 0)

    def test_params_wrong(self):
        self.fail_before_train(lambda a, t: setattr(a.model, "n_params", 1), "model")

    def test_branch_wrong(self):
        self.fail_before_train(lambda a, t: setattr(a.model, "use_region_gru", True), "model")

    def test_actual_fingerprint_wrong(self):
        self.request["config"]["val_split_fp_by_seed"]["0"] = "0" * 12
        self.request["configuration_hash"] = hashlib.sha256(_encode(self.request["config"])).hexdigest()
        self.adapter.mutation = None
        report = self.run_worker()
        self.assertEqual(report["guards"]["fingerprint"]["status"], "FAIL")
        self.assertEqual(self.adapter.trained, 0)

    def test_peer_same_seed_mismatch(self):
        self.request["peer"] = dict(seed=0, branch="bigru", val_split_fp="0" * 12,
                                     configuration_hash=self.request["configuration_hash"])
        report = self.run_worker()
        self.assertEqual(report["guards"]["fingerprint"]["status"], "FAIL")

    def test_different_seed_fingerprints_allowed(self):
        self.f.config.values["val_split_fp_by_seed"]["1"] = fingerprint(["b_B"])
        self.request = request_for(self.f, seed=1)
        def mutate(a, t):
            t.train_loader = FakeLoader([["a", "A"], ["c", "C"]])
            t.val_loader = FakeLoader([["b", "B"]])
            # This test exercises guard logic; fake train need not call k evaluation.
            t.train = lambda: t.best_auprc_model_path.write_bytes(b"MOCK weights")
        self.adapter.mutation = mutate
        self.assertEqual(self.run_worker()["phase"], "train_complete")

    def test_split_overlap(self):
        self.fail_before_train(lambda a, t: setattr(t, "val_loader", FakeLoader([["a", "A"]])), "fingerprint")

    def test_test_leakage(self):
        self.fail_before_train(lambda a, t: setattr(t, "test_loader", FakeLoader([["a", "A"]])), "fingerprint")

    def test_unverified_prevents_construction(self):
        self.f.environment["python"] = "wrong"
        report = self.run_worker()
        self.assertEqual(report["phase"], "failed")
        self.assertEqual(self.adapter.created, 0)

    def test_unverified_actual_fingerprint_blocks_train(self):
        self.request["config"]["val_split_fp_by_seed"]["0"] = None
        self.request["configuration_hash"] = hashlib.sha256(_encode(self.request["config"])).hexdigest()
        report = self.run_worker()
        self.assertEqual(report["guards"]["fingerprint"]["status"], "UNVERIFIED")
        self.assertEqual(self.adapter.trained, 0)

    def test_load_failure_has_fail_evidence(self):
        self.adapter.dataset_class._load_cache = lambda obj: setattr(obj, "data_list", [])
        report = self.run_worker()
        self.assertEqual(report["guards"]["load_only"]["status"], "FAIL")

    def test_guard_evidence_observed_mismatch(self):
        self.adapter.mutation = lambda a, t: setattr(a, "threads", 12)
        report = self.run_worker()
        self.assertEqual(report["guards"]["threads"]["observed"], 12)

    def test_parent_preserves_void_and_does_not_save_train_complete(self):
        report = self.run_worker()
        path = self.f.root / "completion.json"
        path.write_bytes(_encode(report))
        result = dict(completion=report, evidence_path=str(path), log_path=str(self.f.root / "worker.log"),
                      outcome={"state": "exited", "returncode": 0})
        manager = ResultManager(self.f.root / "results")
        self.assertEqual(record_fixture_completion(manager, self.request, result), "train_complete")
        self.assertEqual(len(manager.scan().completed), 0)
        report.update(phase="failed", exit_code=2, failure_reason="fixture guard failure")
        result["outcome"]["returncode"] = 2
        path.write_bytes(_encode(report))
        self.assertEqual(record_fixture_completion(manager, self.request, result), "void")
        self.assertIn(("base", 0), manager.scan().voided)

    def test_unapproved_policy_no_import_or_trainer(self):
        self.request["policies"]["load_only"] = None
        report = self.run_worker()
        self.assertEqual(report["phase"], "failed")
        self.assertEqual(self.adapter.created, 0)
        self.assertEqual(self.adapter.threads, 12)

    def test_rng_restored(self):
        state = random.getstate()
        self.run_worker()
        self.assertEqual(state, random.getstate())

    def test_validation_allowed_and_test_deferred(self):
        original = self.adapter.trainer_module.evaluate_model
        report = self.run_worker()
        self.assertEqual([e["event"] for e in report["evaluation_events"]],
                         ["validation", "test_deferred", "test_deferred"])
        self.assertEqual(len(self.adapter.evaluated), 1)
        self.assertIs(self.adapter.trainer_module.evaluate_model, original)

    def test_bare_val_and_wrong_k_blocked(self):
        with evaluation_gate(self.adapter.trainer_module, ["c_C"], policy="approved-fixture"):
            for kwargs in (dict(split="val", radius=18.0, k=7), dict(split="test", radius=18.0, k=6)):
                with self.assertRaises(ValidationError): self.adapter.trainer_module.evaluate_model(**kwargs)

    def test_cache_build_save_blocked_and_restored(self):
        cls = self.adapter.dataset_class
        originals = {n: getattr(cls, n) for n in ("_load_cache", "_build_dataset", "_save_cache", "_save_cache_hdf5")}
        with load_only(cls, self.f.preflight()["cache"]["observed"], policy="approved-fixture") as events:
            instance = cls("train")
            for name in ("_build_dataset", "_save_cache", "_save_cache_hdf5"):
                with self.assertRaisesRegex(RuntimeError, "BEFORE"): getattr(instance, name)()
        self.assertEqual(len(events), 4)
        for name, value in originals.items(): self.assertIs(getattr(cls, name), value)

    def test_swallowed_cache_error_blocks(self):
        self.adapter.dataset_class._load_cache = lambda obj: setattr(obj, "data_list", [])
        report = self.run_worker()
        self.assertEqual(report["phase"], "failed")
        self.assertEqual(self.adapter.trained, 0)

    def test_cache_changed_after_preflight(self):
        cls = self.adapter.dataset_class
        expected = self.f.preflight()["cache"]["observed"]
        (self.f.cache / "sphere_r18/train_dataset_complete.h5").write_bytes(b"changed")
        with load_only(cls, expected, policy="approved-fixture"), self.assertRaisesRegex(ValidationError, "changed"):
            cls("train")

    def test_real_adapter_locked(self):
        # Kiem CO CHE khoa, khong kiem trang thai repo: RELEASED da mo tu
        # 2026-11-27 (plan.md muc 12). Neu khong khoa lai, import_source() nap
        # that va dua torch vao sys.modules, lam hai test sau trong lop nay do.
        with patch("experiments.production.RELEASED", False):
            with self.assertRaisesRegex(RuntimeError, "LOCKED"): RoBepAdapter(REPO).import_source()
            self.assertEqual(run_worker(self.request, RoBepAdapter(REPO))["phase"], "failed")

    def test_real_cli_locked_before_import(self):
        path = self.f.root / "request.json"
        path.write_text('{"kind":"REAL"}')
        self.assertEqual(main([str(path)]), 2)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("bce", sys.modules)

    def test_no_canonical_success(self):
        report = self.run_worker()
        with self.assertRaisesRegex(ValidationError, "monitor"): canonical_success(report)

    def test_request_digest_mismatch(self):
        self.request["configuration_hash"] = "bad"
        self.assertEqual(self.run_worker()["phase"], "failed")
        self.assertEqual(self.adapter.created, 0)

    def test_unapproved_hooks_do_not_mutate_bindings(self):
        original = self.adapter.dataset_class._load_cache
        with self.assertRaisesRegex(ValidationError, "policy"):
            with load_only(self.adapter.dataset_class, {}): pass
        self.assertIs(self.adapter.dataset_class._load_cache, original)
        with self.assertRaisesRegex(ValidationError, "policy"):
            with evaluation_gate(self.adapter.trainer_module, []): pass

    def test_source_parser_without_importing_training_modules(self):
        # Execute ONLY the source argparse function, not main/imports/Trainer.
        tree = ast.parse((REPO / "main.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
        namespace = {"argparse": argparse}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "main.py:parse_args", "exec"), namespace)
        adapter = RoBepAdapter(REPO)
        adapter.main = SimpleNamespace(parse_args=namespace["parse_args"])
        argv = ["--mode", "train", "--val", "--k_list", "7", "--radii", "18", "--seed", "4", "--use_region_gru"]
        args = adapter.parse_args(argv)
        self.assertEqual((args.seed, args.k_list, args.radii, args.use_region_gru), (4, [7], [18], True))
        self.assertEqual((args.num_epoch, args.batch_size, args.lr, args.zero_ratio), (120, 64, 5e-5, 0.3))
        self.assertNotIn("torch", sys.modules)

    def test_subprocess_environment_and_completion(self):
        # Adapter code itself resides in temp; imports only this stdlib fixture module.
        path = self.f.root / "fixture.py"
        path.write_text("import sys, os\n"
            f"sys.path.insert(0, {str(REPO / 'tests')!r})\n"
            "from test_worker import FakeAdapter, Fixture\n"
            "def make_fixture(request):\n"
            "    assert os.environ['PYTHONHASHSEED'] == '0'\n"
            "    assert os.environ['OMP_NUM_THREADS'] == '4'\n"
            "    assert os.environ['MKL_NUM_THREADS'] == '4'\n"
            "    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
            "    f = Fixture(request['workspace'] + '/child')\n"
            "    f.root = __import__('pathlib').Path(request['workspace'])\n"
            "    return FakeAdapter(f), lambda config, manifest: f.preflight()\n", encoding="utf-8")
        # request config repo must not live inside the output workspace for Phase2 isolation.
        # Supply a sibling isolated workspace; fixture data remain under its child folder.
        with tempfile.TemporaryDirectory(prefix="robep-phase3-launch-") as output:
            target = Path(output) / "fixture.py"
            target.write_bytes(path.read_bytes())
            request = {**self.request, "workspace": output}
            result = launch_fixture_worker(request, target)
            self.assertEqual(result["outcome"]["returncode"], 0, result)
            self.assertEqual(result["completion"]["phase"], "train_complete", result)
            self.assertFalse(result["canonical_success"])


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="robep-phase3-artifacts-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "best_auprc_model.bin"
        self.path.write_bytes(b"MOCK checkpoint")
        self.model = FakeModel("base")
        self.data = {"model_class": "RoBep", "config": self.model.get_config(),
                     "model_state": self.model.state_dict()}
        self.provenance = dict(seed=0, branch="base", source_sha="a" * 40, configuration_hash="b" * 64)
        self.digest = sha256_file(self.path)

    def checkpoint(self):
        return validate_checkpoint(self.root, self.path, self.digest, self.model,
            self.provenance, self.provenance, reader=lambda path: self.data)

    def test_checkpoint_exact_keys_shapes(self): self.assertEqual(self.checkpoint()["sha256"], self.digest)
    def test_checkpoint_missing(self):
        self.path.unlink()
        with self.assertRaises(ValidationError): self.checkpoint()
    def test_checkpoint_hash_mismatch(self):
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValidationError, "hash"): self.checkpoint()
    def test_checkpoint_keys_mismatch(self):
        self.data["model_state"].pop("bias")
        with self.assertRaisesRegex(ValidationError, "keys"): self.checkpoint()
    def test_checkpoint_shapes_mismatch(self):
        self.data["model_state"]["weight"].shape = (99,)
        with self.assertRaisesRegex(ValidationError, "shape"): self.checkpoint()
    def test_checkpoint_branch_config_mismatch(self):
        self.data["config"]["use_region_gru"] = True
        with self.assertRaisesRegex(ValidationError, "config"): self.checkpoint()
    def test_checkpoint_wrong_name(self):
        self.path = self.path.rename(self.root / "best_mcc_model.bin")
        with self.assertRaisesRegex(ValidationError, "AUPRC"): self.checkpoint()
    def test_checkpoint_provenance_mismatch(self):
        with self.assertRaisesRegex(ValidationError, "provenance"):
            validate_checkpoint(self.root, self.path, self.digest, self.model, self.provenance,
                {**self.provenance, "seed": 1}, reader=lambda path: self.data)
    def test_artifact_path_escape(self):
        with self.assertRaisesRegex(ValidationError, "escapes"): safe_path(self.root, "../evil")
    def test_prediction_precision_preserved(self):
        result = validate_predictions(predictions(), ["z_Z"])
        self.assertEqual(result["proteins"][0]["predicted_probabilities"][0], 0.123456789012345)
    def test_prediction_missing_invalid(self):
        for field, value in (("true_epitopes", None), ("true_epitopes", [0, 2]),
                             ("predicted_probabilities", [0.1]), ("predicted_probabilities", [float("nan"), 0.9]),
                             ("num_residues", 3)):
            payload = predictions()
            payload["protein_results"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                validate_predictions(payload, ["z_Z"])
    def test_prediction_missing_protein(self):
        with self.assertRaisesRegex(ValidationError, "coverage"): validate_predictions(predictions(), ["z_Z", "q_Q"])
    def test_prediction_metric_not_per_protein_mean(self):
        payload = predictions()
        payload["probability_metrics"]["auprc"] = 0.5
        with self.assertRaisesRegex(ValidationError, "pooled"): validate_predictions(payload, ["z_Z"])
    def test_bootstrap_labels_match(self):
        with self.assertRaisesRegex(ValidationError, "labels differ"):
            validate_predictions(predictions(), ["z_Z"], expected_labels={"z_Z": [1, 0]})
    def test_ap_ties(self): self.assertEqual(pooled_ap([1, 0], [0.5, 0.5]), 0.5)
    def test_final_eval_fixture_only(self):
        checkpoint = self.checkpoint()
        lock_checkpoint(self.root, checkpoint, "lock.json")
        calls = []
        def evaluator(**kwargs):
            calls.append(kwargs)
            return predictions()
        evaluator.fixture_only = True
        result = final_evaluation(fixture_only=True, policy="approved-fixture-final-eval",
            workspace=self.root, checkpoint=checkpoint, lock_path="lock.json", evaluator=evaluator, expected_ids=["z_Z"])
        self.assertEqual(result["auprc"], 1.0)
        self.assertEqual((calls[0]["k"], calls[0]["radius"], calls[0]["split"]), (7, 18.0, "test"))
        with self.assertRaisesRegex(ValidationError, "LOCKED"):
            final_evaluation(fixture_only=False, policy="approved-fixture-final-eval",
                workspace=self.root, checkpoint=checkpoint, lock_path="lock.json", evaluator=evaluator, expected_ids=["z_Z"])
    def test_selection_cannot_be_overwritten(self):
        checkpoint = self.checkpoint()
        lock_checkpoint(self.root, checkpoint, "lock.json")
        with self.assertRaisesRegex(ValidationError, "already locked"):
            lock_checkpoint(self.root, checkpoint, "lock.json")

    def test_final_eval_requires_lock_and_policy(self):
        checkpoint = self.checkpoint()
        def evaluator(**kwargs): raise AssertionError("must not evaluate")
        evaluator.fixture_only = True
        args = dict(fixture_only=True, workspace=self.root, checkpoint=checkpoint,
                    lock_path="missing.json", evaluator=evaluator, expected_ids=["z_Z"])
        with self.assertRaisesRegex(ValidationError, "policy"):
            final_evaluation(policy=None, **args)
        with self.assertRaisesRegex(ValidationError, "missing"):
            final_evaluation(policy="approved-fixture-final-eval", **args)
