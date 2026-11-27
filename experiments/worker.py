"""Phase 3 worker contracts and policy-controlled hooks. Real entry is ALWAYS locked."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import random
import re
import sys

from .config import ExperimentConfig
from .preflight import (Unverified, approved, evidence, fingerprint, protein_ids,
                        require, run_preflight, sha256_file)
from .result_manager import _atomic_write, _encode, _loads
from .artifact_validator import safe_path, validate_checkpoint, lock_checkpoint

GUARDS = ("dataset", "train_hash", "cache", "load_only", "threads", "model", "fingerprint")
HOOKS = ("load_only", "threads_after_import", "defer_test", "batch_probe_rng_restore")


@contextmanager
def load_only(dataset_class, expected, *, policy=None):
    """Wrap exact SphereGraphDataset methods. Restore even after a constructor fails."""
    require(policy in ("approved-fixture", "approved-production"), "load-only hook policy unresolved")
    originals = {name: getattr(dataset_class, name) for name in
                 ("_load_cache", "_build_dataset", "_save_cache", "_save_cache_hdf5")}
    events = []
    def blocked(instance, *args, **kwargs):
        events.append({"event": "blocked_build_or_write"})
        raise RuntimeError("load-only policy: cache build/write blocked BEFORE execution")
    def load_checked(instance, *args, **kwargs):
        split = instance.data_split
        require(split in expected and instance.radius == 18, "unexpected cache split/radius")
        path = Path(instance.cache_file).resolve()
        require(str(path) == expected[split]["path"] and
                sha256_file(path) == expected[split]["sha256"], "runtime cache changed")
        originals["_load_cache"](instance, *args, **kwargs)
        require(len(instance.data_list) > 0, "cache load swallowed error or filtered all graphs")
        events.append({"event": "load", "split": split, "path": str(path),
                       "graphs_after_filter": len(instance.data_list)})
    def load(instance, *args, **kwargs):
        try:
            return load_checked(instance, *args, **kwargs)
        except Exception as exc:
            events.append({"event": "load_failed", "reason": str(exc)})
            raise
    dataset_class._load_cache = load
    for name in originals:
        if name != "_load_cache":
            setattr(dataset_class, name, blocked)
    try:
        yield events
    finally:
        for name, original in originals.items():
            setattr(dataset_class, name, original)


@contextmanager
def evaluation_gate(module, val_ids, *, policy=None):
    """trainer.py binding only: validation with explicit antigens passes; test deferred."""
    require(policy in ("approved-fixture", "approved-production"), "evaluation hook policy unresolved")
    original, events = module.evaluate_model, []
    def gated(*args, **kwargs):
        event = {"event": "rejected_evaluation", "split": kwargs.get("split")}
        events.append(event)
        # Pinned caller uses keyword args. Reject ambiguous/new call forms.
        require(not args, "unexpected evaluator positional call")
        split = kwargs.get("split")
        require(kwargs.get("k") == 7 and kwargs.get("radius") == 18.0,
                "evaluation radius/k differs from plan")
        if split == "test":
            require(kwargs.get("antigens") is None, "unexpected test antigen override")
            event.update(event="test_deferred", checkpoint=str(kwargs.get("model_path")))
            # Pinned Trainer does not inspect either test return value (trainer.py:334-356).
            return None
        pairs = [list(p) for p in kwargs.get("antigens", [])]
        require(split == "val" and set(protein_ids(pairs)) == set(val_ids),
                "validation requires exact actual validation antigens")
        require(kwargs.get("save_results") is False, "validation must not publish final artifacts")
        event.update(event="validation", antigens=sorted(val_ids))
        return original(**kwargs)
    module.evaluate_model = gated
    try:
        yield events
    finally:
        module.evaluate_model = original


class RoBepAdapter:
    """Dormant real adapter. No imports/Trainer construction permitted in this phase.

    _import_source is the reviewed binding for a FUTURE independently approved entry;
    Phase 3 entry points reject this adapter before invoking it.
    """
    fixture_only = False

    def __init__(self, repository):
        self.repository = Path(repository).resolve()

    def import_source(self):
        from .production import require_runtime
        require_runtime()
        self._import_source()

    def _import_source(self):
        # Never import arbitrary main from cwd; validate every relevant module origin.
        sys.path.insert(0, str(self.repository / "src"))
        for name, relative in (("bce", "src/bce/__init__.py"),
                               ("bce.data.data", "src/bce/data/data.py"),
                               ("bce.model.RoBep", "src/bce/model/RoBep.py"),
                               ("bce.utils.results", "src/bce/utils/results.py"),
                               ("bce.utils.constants", "src/bce/utils/constants.py"),
                               ("bce.utils.trainer", "src/bce/utils/trainer.py"),
                               ("bce.utils.tools", "src/bce/utils/tools.py")):
            spec = importlib.util.find_spec(name)
            require(spec is not None and Path(spec.origin).resolve() == self.repository / relative,
                    f"wrong module origin: {name}")
            module = importlib.import_module(name)
            require(Path(module.__file__).resolve() == self.repository / relative,
                    f"already-loaded module mismatch: {name}")
        spec = importlib.util.spec_from_file_location("_robep_pinned_main", self.repository / "main.py")
        self.main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.main)
        self.torch = self.main.torch
        self.trainer_module = sys.modules["bce.utils.trainer"]
        self.dataset_class = sys.modules["bce.data.data"].SphereGraphDataset

    def parse_args(self, argv):
        previous = sys.argv
        try:
            sys.argv = [str(self.repository / "main.py"), *argv]
            return self.main.parse_args()
        finally:
            sys.argv = previous

    def set_seed(self, seed):
        self.main.set_seed(seed)

    def make_trainer(self, args):
        # Change only trainer's output binding. Data/loading BASE_DIR stays pinned.
        root = getattr(self, "output_root", None)
        require(root is not None, "production output routing missing")
        original = self.trainer_module.BASE_DIR
        try:
            self.trainer_module.BASE_DIR = root
            trainer = self.main.Trainer(args)
        finally:
            self.trainer_module.BASE_DIR = original
        for field in ("results_dir", "model_dir", "best_auprc_model_path"):
            require(Path(getattr(trainer, field)).resolve().is_relative_to(Path(root).resolve()),
                    "Trainer output escaped attempt")
        return trainer

    def make_model(self, args):
        return sys.modules["bce.model.RoBep"].get_model(args)

    def evaluate(self, **kwargs):
        # Pinned save_results=True with explicit output_dir leaves model_name unbound.
        # Persist the full-precision return value at our boundary instead.
        return sys.modules["bce.utils.results"].evaluate_model(**kwargs, save_results=False)

    @contextmanager
    def preserve_rng(self, loader):
        import numpy as np
        require(loader.num_workers == 0 and loader.generator is None,
                "batch probe supports only source default workers=0, generator=None")
        py, numpy_state, torch_state = random.getstate(), np.random.get_state(), self.torch.get_rng_state()
        try:
            yield
        finally:
            random.setstate(py)
            np.random.set_state(numpy_state)
            self.torch.set_rng_state(torch_state)

    def read_checkpoint(self, path):
        return self.torch.load(path, map_location="cpu", weights_only=True)


def validate_request(request):
    require(isinstance(request, dict), "request must be object")
    require(request.get("kind") == "MOCK_PHASE3", "REAL WORKER LOCKED in Phase 3")
    require(type(request.get("seed")) is int and 0 <= request["seed"] < 15 and
            request.get("branch") in ("base", "bigru"), "invalid run identity")
    require(isinstance(request.get("attempt_id"), str) and
            re.fullmatch(r"MOCK_[a-zA-Z0-9_\-]+", request["attempt_id"]), "invalid attempt id")
    config = ExperimentConfig.from_mapping(request["config"], request["config_base"])
    if request.get("fixture_layout") == "embedded":
        require(config.path("repository") == Path(request["workspace"]).resolve() / "MOCK_source",
                "embedded fixture source must be MOCK_source within workspace")
    official = Path(__file__).resolve().parents[1]
    require(not config.path("repository").is_relative_to(official) and
            not official.is_relative_to(config.path("repository")),
            "fixture configuration must reference an isolated fake repository")
    digest = hashlib.sha256(_encode(config.values)).hexdigest()
    require(request.get("configuration_hash") == digest, "configuration digest mismatch")
    policies = request.get("policies", {})
    if not all(policies.get(key) == "approved-fixture" for key in HOOKS + ("train",)):
        raise Unverified("runtime hook/execution policies require explicit fixture approval")
    require(config.values["evaluation_policy"] == "deferred", "deferred evaluation policy required")
    require(request.get("approval_scope") == "fixture-only", "scientific approval not established")
    return config


def _dataset_ids(dataset):
    # Direct indexing avoids DataLoader sampling/extra models/RNG consumption.
    pairs = [[dataset[i].pdb_id, dataset[i].chain_id] for i in range(len(dataset))]
    unique = sorted({tuple(p) for p in pairs})
    return protein_ids([list(p) for p in unique])


def run_worker(request, adapter, *, preflight_runner=run_preflight):
    return _run_worker(request, adapter, preflight_runner=preflight_runner)


def _run_worker(request, adapter, *, preflight_runner=run_preflight,
                request_validator=validate_request, kind="MOCK_PHASE3", fixture=True):
    """Returns completion evidence, NEVER a canonical success record."""
    if not isinstance(request, dict):
        request = {}
    report = {"kind": kind, "phase": "failed", "exit_code": 2,
              "worker_pid": os.getpid(),
              "attempt_id": request.get("attempt_id"), "branch": request.get("branch"),
              "seed": request.get("seed"), "configuration_hash": request.get("configuration_hash"),
              "guards": {name: evidence(name, None, lambda: approved(None, "not reached")) for name in GUARDS}}
    events = []
    try:
        config = request_validator(request)
        require(getattr(adapter, "fixture_only", None) is fixture, "worker adapter domain mismatch")
        workspace = Path(request["workspace"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        require(not workspace.is_relative_to(repo) and not repo.is_relative_to(workspace),
                "fixture workspace must be outside project repository")
        report["preflight"] = preflight_runner(config, request["manifest"])
        preflight = report["preflight"]
        report["guards"]["train_hash"] = {**preflight["train_hash"], "name": "train_hash"}
        report["guards"]["cache"] = {**preflight["cache"], "name": "cache"}
        if any(row["status"] != "PASS" for row in preflight.values()):
            raise Unverified("preflight did not PASS all checks")
        adapter.import_source()
        # Import trainer sets 12; approved correction happens AFTER all source imports.
        adapter.torch.set_num_threads(2)
        from .run_experiments import planned_argv, schedule
        spec = next(s for s in schedule(config) if (s.seed, s.branch) == (request["seed"], request["branch"]))
        args = adapter.parse_args(planned_argv(spec)[3:])
        require(args.mode == "train" and args.val and args.k_list == [7] and args.radii == [18]
                and args.seed == spec.seed and args.device_id == spec.device_id
                and args.use_region_gru is (spec.branch == "bigru"), "parsed args differ from run spec")
        if not fixture:
            adapter.output_root = safe_path(workspace, request["attempt_id"], must_exist=False)
        args.timestamp = request["attempt_id"]
        adapter.set_seed(args.seed)
        with load_only(adapter.dataset_class, preflight["cache"]["observed"],
                       policy=request["policies"]["load_only"]) as events:
            trainer = adapter.make_trainer(args)  # exactly once; no probe model/loader
            def loaded():
                require(len(events) == 2 and {e.get("split") for e in events} == {"train", "test"}
                        and all(e["event"] == "load" for e in events), "expected train/test load events missing")
                return list(events)
            report["guards"]["load_only"] = evidence("load_only", ["train", "test"], loaded)
            ids = {}
            def datasets():
                counts = {}
                for split in ("train", "val", "test"):
                    loader = getattr(trainer, f"{split}_loader")
                    require(len(loader.dataset) > 0, f"empty {split} dataset")
                    ids[split] = _dataset_ids(loader.dataset)
                    counts[split] = {"graphs": len(loader.dataset), "antigens": len(ids[split]),
                                     "protein_ids": ids[split]}
                require(len(trainer.train_loader) > 0, "train has no batches")
                with adapter.preserve_rng(trainer.train_loader):
                    batch = next(iter(trainer.train_loader), None)
                    require(batch is not None and batch.num_graphs > 0 and batch.num_nodes > 0,
                            "train has no actual nonempty batch")
                counts["actual_batch_checked"] = True
                return counts
            report["guards"]["dataset"] = evidence("dataset", "nonempty graphs/antigens/batch", datasets)
            def threads():
                observed = adapter.torch.get_num_threads()
                require(observed == 2, "CPU threads must equal 2", observed)
                return observed
            report["guards"]["threads"] = evidence("threads", 2, threads)
            def model_check():
                model = trainer.model
                n = sum(p.numel() for p in model.parameters())
                branch_flag = spec.branch == "bigru"
                require(n == spec.expected_n_params, "model parameter count mismatch", n)
                require(model.use_region_gru is branch_flag and
                        model.get_config().get("use_region_gru") is branch_flag, "model branch mismatch",
                        model.get_config())
                return {"n_params": n, "config": model.get_config()}
            report["guards"]["model"] = evidence("model", spec.expected_n_params, model_check)
            def split_check():
                require(set(ids) == {"train", "val", "test"}, "dataset evidence incomplete")
                train, val, test = (set(ids[k]) for k in ("train", "val", "test"))
                split = preflight["train_hash"]["observed"]
                require(not train & val and not (train | val) & test and
                        (train | val) <= set(split["train"]) and test <= set(split["test"]),
                        "runtime split leakage/foreign protein")
                value = fingerprint(val)
                expected = (config.values["val_split_fp_by_seed"] or {}).get(str(spec.seed))
                require(value == approved(expected, "actual fingerprint for seed"), "actual fingerprint mismatch",
                        {"val_split_fp": value, "validation_proteins": sorted(val)})
                peer = request.get("peer")
                if peer is not None:
                    require(peer.get("seed") == spec.seed and peer.get("branch") != spec.branch and
                            peer.get("branch") in ("base", "bigru") and
                            peer.get("configuration_hash") == request["configuration_hash"] and
                            peer.get("val_split_fp") == value, "paired branch fingerprint mismatch")
                return {"val_split_fp": value, "validation_proteins": sorted(val),
                        "split_fp": preflight["reference"]["observed"],
                        "python": preflight["environment"]["observed"]["python"],
                        "peer_checked": peer is not None}
            report["guards"]["fingerprint"] = evidence("fingerprint", config.values["split_fp"], split_check)
            if any(row["status"] != "PASS" for row in report["guards"].values()):
                raise Unverified("runtime guards did not all PASS; train forbidden")
            with evaluation_gate(adapter.trainer_module, ids["val"],
                                 policy=request["policies"]["defer_test"]) as eval_events:
                report["evaluation_events"] = eval_events
                report["guards"]["threads"] = evidence("threads", 2, threads)
                require(report["guards"]["threads"]["status"] == "PASS",
                        "CPU thread recheck failed before train")
                trainer.train()
            require(all(e["event"] != "rejected_evaluation" for e in eval_events),
                    "trainer swallowed a rejected evaluation call")
            require(all(e["event"] == "load" for e in events), "cache build/write attempted during train")
            provenance = {"seed": spec.seed, "branch": spec.branch,
                          "configuration_hash": request["configuration_hash"],
                          "source_sha": config.values["source_sha"]}
            path = safe_path(workspace, trainer.best_auprc_model_path)
            checkpoint = validate_checkpoint(workspace, path, sha256_file(path), trainer.model,
                provenance, provenance, reader=adapter.read_checkpoint)
            lock = lock_checkpoint(workspace, checkpoint, path.parent / "checkpoint_lock.json")
            report.update(phase="train_complete", exit_code=0, checkpoint=checkpoint,
                          checkpoint_lock=str(lock), final_eval=None)
    except Exception as exc:
        report["failure_reason"] = f"{type(exc).__name__}: {exc}"
        if events and any(e["event"] != "load" for e in events):
            report["guards"]["load_only"].update(status="FAIL", observed=list(events),
                evidence=list(events), failure_reason="cache build/write attempted")
    finally:
        report["cache_events"] = list(events)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("--fixture-file")
    args = parser.parse_args(argv)
    try:
        request = _loads(Path(args.request).read_text(encoding="utf-8"))
        validate_request(request)  # real/unknown kinds rejected before imports or output
        workspace = Path(request["workspace"]).resolve()
        from .run_experiments import _check_workspace
        guard_repo = (Path(__file__).resolve().parents[1] if request.get("fixture_layout") == "embedded"
                      else Path(request["config_base"]) / request["config"]["paths"]["repository"])
        _check_workspace(workspace, guard_repo)
        require(args.fixture_file is not None, "REAL WORKER LOCKED: fixture adapter required")
        fixture_path = safe_path(workspace, args.fixture_file)
        output = safe_path(workspace, request["output"], must_exist=False)
        spec = importlib.util.spec_from_file_location("_isolated_phase3_fixture", fixture_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        adapter, preflight_runner = module.make_fixture(request)
        report = run_worker(request, adapter, preflight_runner=preflight_runner)
        _atomic_write(output, _encode(report))
        return report["exit_code"]
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
