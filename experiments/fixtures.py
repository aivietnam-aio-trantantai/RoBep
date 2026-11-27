"""Explicit stdlib-only E2E fixtures. Never imports RoBep, torch, psutil or NVML.

Fake data/cache/checkpoints are small JSON documents marked MOCK. These adapters
exercise the production tooling validators, not the scientific computation.
"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

from .config import ENVIRONMENT, ExperimentConfig
from .preflight import (CACHE_FIELDS, fingerprint, protein_ids, reference_fingerprint,
                        require, run_preflight, sha256_file, train_hash)
from .result_manager import PARAM_COUNTS, _atomic_write, _encode, _loads
from .monitor import MIB, ResourceMonitor


def write(path, value):
    _atomic_write(Path(path), _encode(value))


def read(path):
    return _loads(Path(path).read_text(encoding="utf-8"))


def prepare(config, workspace, source):
    """Generate an isolated synthetic profile; never fill/modify scientific config."""
    root = Path(workspace)
    values = read_copy(config.values)
    n = values["n_antigens"] if values["n_antigens"] is not None else 6
    require(n >= 2, "E2E fixture needs at least two synthetic train proteins")
    pairs = [[f"MOCK{i:04d}", "A"] for i in range(n)]
    splits = {"train": pairs, "test": [["MOCK_TEST", "A"]]}
    # protein ID parser deliberately prohibits '_' in components.
    splits["test"] = [["MOCKTEST", "A"]]
    data = root / "MOCK_source/data"
    write(data / "epitopes/data_splits.json", splits)
    cache = data / "region_cache"
    cache_manifest = {"train_hash": train_hash(pairs), "radius": 18,
                      "provenance": {"kind": "MOCK", "source_sha": values["source_sha"]}, "files": {}}
    for split, antigens in splits.items():
        path = cache / "sphere_r18" / f"{split}_dataset_complete.h5"
        write(path, {"artifact_kind": "MOCK", "split": split, "antigens": antigens})
        cache_manifest["files"][split] = {"sha256": sha256_file(path), "num_samples": len(antigens),
                                          "antigens": antigens}
    write(cache / "manifest.json", cache_manifest)
    (cache / ".train_hash").write_text(train_hash(pairs), encoding="utf-8")
    values.update(n_antigens=n, train_hash=train_hash(pairs),
        patch_hash=hashlib.sha256(b"MOCK patches").hexdigest()[:12],
        split_fp=reference_fingerprint(data / "epitopes/data_splits.json"),
        val_split_fp_by_seed={str(i): fingerprint(protein_ids([pairs[i % n]])) for i in range(15)},
        cache_hash=hashlib.sha256(_encode(cache_manifest)).hexdigest(), evaluation_policy="deferred",
        versions={"python": ".".join(map(str, sys.version_info[:3])), "torch": "MOCK",
                  "torch_geometric": "MOCK", "esm": "MOCK"},
        paths={"repository": "MOCK_source", "data": "MOCK_source/data", "cache": "MOCK_source/data/region_cache",
               "results": "results", "state": "state", "artifacts": "."},
        monitor={"interval_sec": .05, "resource_policy": "approved-fixture", "duration_policy": "approved-fixture",
                 "gpu_uuid": "GPU-MOCK", "required": ["ram", "vram", "duration"]})
    profile = ExperimentConfig.from_mapping(values, root)
    write(root / "MOCK_config.json", profile.values)
    manifest = {"train_hash": values["train_hash"], "test": splits["test"],
                "test_labels": {"MOCKTEST_A": [0, 1]}, "cache": cache_manifest}
    write(root / "MOCK_data_manifest.json", manifest)
    return profile


def read_copy(value):
    return _loads(_encode(value).decode("utf-8"))


class H5(dict):
    def __enter__(self): return self
    def __exit__(self, *args): return False


def open_cache(path, mode):
    require(mode == "r", "MOCK preflight cache read-only")
    document = read(path)
    require(document["artifact_kind"] == "MOCK", "fixture cache marker missing")
    hf = H5()
    hf.attrs = {"num_samples": len(document["antigens"]), "radius": 18,
                "data_split": document["split"], "complete_dataset": True}
    for i, (pdb, chain) in enumerate(document["antigens"]):
        group = H5({name: SimpleNamespace(shape=(1,)) for name in CACHE_FIELDS})
        group.attrs = dict(pdb_id=pdb, chain_id=chain, num_nodes=1, precision=1., center_idx=0)
        hf[f"graph_{i}"] = group
    return hf


def preflight(request):
    config = ExperimentConfig.from_mapping(request["config"], request["config_base"])
    def run(config, manifest):
        rows = run_preflight(config, manifest, cache_opener=open_cache,
            source_verifier=lambda repo, sha: {"source_sha": sha, "repo_head": request["expected_repo_head"],
                                               "repository": str(repo), "artifact_kind": "MOCK"},
            environment_probe=lambda: {**config.values["versions"], "environment": dict(ENVIRONMENT),
                                        "bce_file": str(config.path("repository") / "src/bce/__init__.py")})
        behavior = request.get("behavior")
        if behavior in ("cache_invalid", "guard_unverified"):
            key = "cache" if behavior == "cache_invalid" else "reference"
            rows[key].update(status="FAIL" if behavior == "cache_invalid" else "UNVERIFIED",
                             failure_reason=f"MOCK {behavior}")
        return rows
    return run


class Model:
    def __init__(self, branch):
        self.use_region_gru = branch == "bigru"
        self.n = PARAM_COUNTS[branch]
    def parameters(self): return [SimpleNamespace(numel=lambda: self.n)]
    def get_config(self): return {"use_region_gru": self.use_region_gru, "artifact_kind": "MOCK"}
    def state_dict(self): return {"MOCK_weight": SimpleNamespace(shape=(2, 3))}


def read_checkpoint(path):
    doc = read(path)
    require(doc.pop("artifact_kind") == "MOCK", "checkpoint fixture marker missing")
    doc["model_state"] = {key: SimpleNamespace(shape=tuple(shape)) for key, shape in doc["model_state"].items()}
    return doc


class Loader:
    def __init__(self, pairs): self.dataset = [SimpleNamespace(pdb_id=a, chain_id=b) for a,b in pairs]
    def __len__(self): return int(bool(self.dataset))
    def __iter__(self):
        if self.dataset:
            yield SimpleNamespace(num_nodes=len(self.dataset), num_graphs=len(self.dataset))


class Adapter:
    fixture_only = True
    def __init__(self, request):
        self.request, self.threads = request, 12
        self.torch = SimpleNamespace(set_num_threads=lambda value: setattr(self, "threads", value),
                                    get_num_threads=lambda: self.threads)
        self.trainer_module = SimpleNamespace(evaluate_model=lambda **kw: {"voted_metrics": {"mcc": .1},
                                                                           "probability_metrics": {"auprc": .123}})
        config = ExperimentConfig.from_mapping(request["config"], request["config_base"])
        class Dataset:
            def __init__(ds, split):
                ds.data_split, ds.radius = split, 18
                ds.cache_file = config.path("cache") / "sphere_r18" / f"{split}_dataset_complete.h5"
                ds._load_cache()
            def _load_cache(ds): ds.data_list = read(ds.cache_file)["antigens"]
            def _build_dataset(ds): raise AssertionError("MOCK build body must not execute")
            def _save_cache(ds): raise AssertionError("MOCK save body must not execute")
            def _save_cache_hdf5(ds): raise AssertionError("MOCK write body must not execute")
        self.dataset_class = Dataset
    def import_source(self): self.threads = 12
    def parse_args(self, argv):
        # Same parse function as source, AST only: no source module imports.
        import argparse, ast
        main = Path(__file__).resolve().parents[1] / "main.py"
        tree = ast.parse(main.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "parse_args")
        scope = {"argparse": argparse}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "MOCK argparse fixture", "exec"), scope)
        previous = sys.argv
        try:
            sys.argv = ["MOCK", *argv]
            return scope["parse_args"]()
        finally: sys.argv = previous
    def set_seed(self, seed): pass  # no scientific RNG or model computation in fixture
    @contextmanager
    def preserve_rng(self, loader):
        state = random.getstate()
        try: yield
        finally: random.setstate(state)
    def read_checkpoint(self, path): return read_checkpoint(path)
    def make_trainer(self, args):
        request = self.request
        behavior = request.get("behavior")
        train_cache, test_cache = self.dataset_class("train"), self.dataset_class("test")
        pairs = train_cache.data_list
        val = [pairs[args.seed % len(pairs)]]
        train = [p for p in pairs if p not in val]
        model = Model(request["branch"])
        path = Path(request["workspace"]) / request["attempt_id"] / "model/best_auprc_model.bin"
        trainer = SimpleNamespace(model=model, train_loader=Loader(train), val_loader=Loader(val),
                                  test_loader=Loader(test_cache.data_list), best_auprc_model_path=path)
        if behavior == "params": model.n += 1
        if behavior == "fingerprint":
            # Keep splits disjoint so this scenario fails the fingerprint check itself.
            trainer.val_loader = Loader([train[0]])
            trainer.train_loader = Loader(train[1:] + val)
        if behavior == "guard_fail": trainer.train_loader = Loader([])
        def train_fn():
            if behavior == "exit": raise SystemExit(7)
            if behavior == "interrupt": raise KeyboardInterrupt
            if behavior == "timeout": time.sleep(60)
            self.trainer_module.evaluate_model(split="val", antigens=[tuple(p) for p in val],
                model_path=path.parent / "best_mcc_model.bin", k=7, radius=18.0, save_results=False)
            if behavior != "checkpoint_missing":
                write(path, {"artifact_kind": "MOCK", "model_class": "RoBep", "config": model.get_config(),
                             "model_state": {"MOCK_weight": [2, 3]}})
            for name in ("best_auprc_model.bin", "best_mcc_model.bin"):
                self.trainer_module.evaluate_model(split="test", model_path=path.parent / name, radius=18.0, k=7)
        trainer.train = train_fn
        return trainer


def make_fixture(request):
    print(f"MOCK guarded worker: {request['branch']} seed={request['seed']} attempt={request['attempt_id']}")
    return Adapter(request), preflight(request)


class RAM:
    def bind(self, pid): self.pid = pid
    def same_process(self, pid, created): return pid == self.pid and created == 1
    def sample(self):
        return dict(rss_bytes=8*MIB, processes={self.pid: 1}, rss_by_pid={self.pid: 8*MIB}, errors=[], notices=[])


class GPU:
    def open(self): return dict(uuid="GPU-MOCK", name="MOCK GPU (no device accessed)", index=0)
    def sample(self, processes):
        return dict(vram_bytes=4*MIB, vram_by_pid={next(iter(processes)): 4*MIB})
    def close(self): pass


def monitor_factory(identity, output_path, behavior=None):
    def gpu():
        if behavior == "monitor_failure": raise RuntimeError("MOCK monitor failure")
        return GPU()
    return ResourceMonitor(identity, interval_sec=.05, kind="MOCK_PHASE4", ram_factory=RAM,
                           gpu_factory=gpu, output_path=output_path)


def evaluate(request_path):
    from .artifact_validator import final_evaluation
    from .finalizer import identity
    request = read(request_path)
    print(f"MOCK final evaluation: {request['attempt_id']}")
    require(request["kind"] == "MOCK_PHASE3" and request["policies"]["final_eval"] == "approved-fixture",
            "real evaluation forbidden")
    workspace = Path(request["workspace"])
    completion = read(workspace / request["attempt_id"] / "completion.json")
    checkpoint = completion["checkpoint"]
    results = {"probability_metrics": {"auprc": 1.0}, "protein_results": [
        {"pdb_id": "MOCKTEST", "chain_id": "A", "num_residues": 2,
         "true_epitopes": [0, 1], "predicted_probabilities": [.125, .875]}]}
    def evaluator(**kwargs): return results
    evaluator.fixture_only = True
    final_evaluation(fixture_only=True, policy="approved-fixture-final-eval", workspace=workspace,
        checkpoint=checkpoint, lock_path=completion["checkpoint_lock"], evaluator=evaluator,
        expected_ids=protein_ids(request["manifest"]["test"]), expected_labels=request["manifest"]["test_labels"])
    behavior = request.get("behavior")
    if behavior == "predictions_missing": return 0
    if behavior == "predictions_incomplete": results["protein_results"] = []
    envelope = {"artifact_kind": "MOCK_PHASE4", **identity(request, "final_eval"), "status": "complete",
                "worker_pid": os.getpid(), "source_sha": request["config"]["source_sha"], "gpu_uuid": "GPU-MOCK",
                "split": "val" if behavior == "validation_metric" else "test", "radius": 18.0, "k": 7,
                "checkpoint_path": checkpoint["path"], "checkpoint_hash": checkpoint["sha256"], "result": results}
    write(workspace / request["attempt_id"] / request["evaluation_dir"] / "evaluation.json", envelope)
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate(sys.argv[1]))
