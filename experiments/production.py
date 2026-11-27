"""Conditional production interfaces. Phase 6A cannot authorize real execution.

Approval bundle digests must come from the team's independent handoff channel.
Integrity pinning is not a digital signature or a replacement for human review.
No model/package imports occur while loading/planning a handoff.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

from .config import ExperimentConfig, load_config
from .preflight import require, protein_ids, sha256_file, run_preflight
from .result_manager import _loads, _encode, _atomic_write
from .run_experiments import RealExecutionLocked, verify_source, schedule, planned_argv, execute_process, _check_workspace

LOCK = "PHASE6A_REAL_LOCKED: Phase 6B/6C runtime acceptance and reviewed release required"
APPROVALS = ("configuration", "dataset_cache", "environment", "runtime_hooks", "evaluation_policy",
             "resource_policy", "runtime_acceptance", "patch_provenance", "output_routing")
POLICIES = ("load_only", "threads_after_import", "defer_test", "batch_probe_rng_restore", "train", "final_eval", "finalize")


# Phase 6B/6C reviewed release. Hang so ma nguon, dung nhu yeu cau cua ranh gioi nay:
# khong doc JSON, khong doc bien moi truong, khong co co dong lenh. Khoa lai = doi True
# thanh False.
#
#   released_by   : Tran Tan Tai
#   released_at   : 2026-11-27 (UTC+07:00)
#   evidence      : experiments/PRODUCTION_EVIDENCE_2026-11-27.md
#                   sha256 34a8e1d2a8212f447edd8a1d86f99db7454adc91fd9b71be728162a864801ef5
#   bundle        : experiments/production_handoff.json
#                   sha256 bed79083d4b956adc80a9f12947ca9fe744a1480feda4070dacbdd2a4c70a91c
#   source_sha    : 61462c30adeadba2a637b7029f33fb62942f70c8
#   runner_hash   : 7abf960da9fa0ca950e85d31ec102890694651e3e57037b22c4f8d76e41f65ee
#
# Co so an toan: moi loi goi require_runtime() deu nam SAU validate_request(), tuc sau
# khi load_handoff() da kiem xong 9 phe duyet, cau hinh, manifest, 144 nhan test, 576
# file kiem ke, cache_hash, patch_provenance va xac minh ma nguon. Xem train_worker,
# finalizer va evaluation_worker trong chinh file nay. Mo chot nay KHONG bo qua cong gac.
#
# Gioi han da ghi nhan: resource_policy va runtime_acceptance duoc ky tren co so soat
# ma nguon, KHONG phai bang chung thuc nghiem. Run dau tien qua runner la phep nghiem
# thu. Neu no lo ra loi, dat RELEASED = False va thu hoi phe duyet.
RELEASED = True


def require_runtime():
    # Deliberate code boundary, never controlled by JSON, env vars or CLI switches.
    if not RELEASED:
        raise RealExecutionLocked(LOCK)


def digest(value):
    return hashlib.sha256(_encode(value)).hexdigest()


def read(path):
    return _loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    _atomic_write(Path(path), _encode(value))


def reject_fixture(value):
    if isinstance(value, dict):
        for v in value.values(): reject_fixture(v)
    elif isinstance(value, list):
        for v in value: reject_fixture(v)
    elif isinstance(value, str):
        require(not any(token in value.lower() for token in ("mock", "fixture", "synthetic")),
                "fixture evidence forbidden in production")


@dataclass(frozen=True)
class Handoff:
    config: ExperimentConfig
    manifest: dict
    bundle: dict
    path: Path
    sha256: str
    source: dict


def load_handoff(path, expected_sha256, *, source_verifier=verify_source):
    """Strict read-only loader. A missing/partial template never passes readiness."""
    path = Path(path).resolve()
    require(isinstance(expected_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", expected_sha256),
            "independently supplied approval bundle SHA256 required")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_sha256, "handoff digest mismatch")
    bundle = _loads(raw.decode("utf-8"))
    require(isinstance(bundle, dict) and set(bundle) == {"kind", "config", "manifest", "approvals"},
            "handoff schema mismatch")
    require(bundle["kind"] == "PRODUCTION_HANDOFF", "production handoff required")
    reject_fixture(bundle)
    def document(name):
        entry = bundle[name]
        require(isinstance(entry, dict) and set(entry) == {"path", "sha256"}, f"missing {name} manifest reference")
        require(isinstance(entry["path"], str) and entry["path"] and isinstance(entry["sha256"], str) and
                re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), f"unresolved {name} file reference")
        target = (path.parent / entry["path"]).resolve()
        require(sha256_file(target) == entry["sha256"], f"{name} file digest mismatch")
        return target, read(target)
    config_path, values = document("config")
    config = ExperimentConfig.from_mapping(values, config_path.parent)
    require(not config.unresolved(), f"unresolved production configuration: {config.unresolved()}")
    reject_fixture(values)
    require(config.values["evaluation_policy"] == "deferred", "only reviewed deferred policy supported")
    require(all(config.values["monitor"][k] == "approved-production" for k in ("resource_policy", "duration_policy")),
            "production measurement policy required")
    _, manifest = document("manifest")
    reject_fixture(manifest)
    require(isinstance(manifest, dict) and set(manifest) == {"train_hash", "test", "test_labels", "cache", "evaluation_inputs", "patch_provenance"},
            "production manifest incomplete")
    ids = protein_ids(manifest["test"])
    require(isinstance(manifest["test_labels"], dict) and set(manifest["test_labels"]) == set(ids), "test label coverage missing")
    for labels in manifest["test_labels"].values():
        require(isinstance(labels, list) and labels and all(type(y) is int and y in (0,1) for y in labels), "invalid test labels")
    require(manifest["train_hash"] == values["train_hash"] and digest(manifest["cache"]) == values["cache_hash"],
            "manifest/config mismatch")
    require(isinstance(manifest["cache"], dict) and set(manifest["cache"].get("files", {})) == {"train", "test"} and
            manifest["cache"].get("train_hash") == values["train_hash"] and manifest["cache"].get("radius") == 18,
            "cache manifest incomplete")
    patch = manifest["patch_provenance"]
    require(isinstance(patch, dict) and patch.get("patch_hash") == values["patch_hash"] and
            bool(patch.get("method")) and bool(patch.get("evidence_sha256")), "patch provenance unresolved")
    require(isinstance(manifest["evaluation_inputs"], dict) and manifest["evaluation_inputs"], "evaluation input inventory missing")
    for relative, checksum in manifest["evaluation_inputs"].items():
        candidate = Path(relative)
        require(not candidate.is_absolute() and ".." not in candidate.parts and isinstance(checksum, str) and
                re.fullmatch(r"[0-9a-f]{64}", checksum), "invalid evaluation input inventory")
    approvals = bundle["approvals"]
    require(isinstance(approvals, dict) and set(approvals) == set(APPROVALS), "missing production approval")
    for name, row in approvals.items():
        require(isinstance(row, dict) and row.get("scope") == "production" and row.get("status") == "approved" and
                all(isinstance(row.get(k), str) and row[k].strip() for k in ("approval_id", "reviewer", "timestamp", "evidence_sha256")) and
                row.get("configuration_hash") == digest(values) and row.get("manifest_hash") == digest(manifest) and
                row.get("source_sha") == values["source_sha"], f"invalid approval: {name}")
        require(re.fullmatch(r"[0-9a-f]{64}", row["evidence_sha256"]) and
                datetime.fromisoformat(row["timestamp"]).utcoffset() is not None, f"invalid approval evidence/time: {name}")
    from .pipeline import tool_hash
    require(approvals["runtime_acceptance"].get("runner_hash") == tool_hash(), "runtime acceptance is for different tooling")
    require(approvals["runtime_hooks"].get("policies") == {k: "approved-production" for k in POLICIES}, "hook approvals incomplete")
    require(approvals["evaluation_policy"].get("policy") == "all-30-checkpoints-before-test", "global eval policy missing")
    source = source_verifier(config.path("repository"), values["source_sha"])
    require(source.get("source_sha") == values["source_sha"] and source.get("repo_head"), "source audit failed")
    return Handoff(config, manifest, bundle, path, expected_sha256, source)


def make_request(handoff, workspace, spec, *, attempt_id=None):
    workspace = Path(workspace).resolve()
    _check_workspace(workspace, handoff.config.path("repository"))
    require(handoff.config.path("artifacts") == workspace and handoff.config.path("results") == workspace / "results" and
            handoff.config.path("state") == workspace / "state", "configured output roots differ from workspace")
    return {"kind": "PRODUCTION", "approval_scope": "production", "bundle_path": str(handoff.path),
            "bundle_sha256": handoff.sha256, "config": handoff.config.values, "config_base": str(handoff.config.base_dir),
            "configuration_hash": digest(handoff.config.values), "manifest": handoff.manifest,
            "expected_repo_head": handoff.source["repo_head"], "workspace": str(workspace),
            "branch": spec.branch, "seed": spec.seed,
            "attempt_id": attempt_id or f"RUN_{spec.identity}_{uuid.uuid4().hex}",
            "policies": {k: "approved-production" for k in POLICIES}}


def validate_request(request, *, loader=load_handoff):
    require(isinstance(request, dict) and request.get("kind") == "PRODUCTION" and
            request.get("approval_scope") == "production", "production request required")
    reject_fixture(request)
    handoff = loader(request["bundle_path"], request["bundle_sha256"])
    require(type(request.get("seed")) is int and request["seed"] in range(15) and request.get("branch") in ("base", "bigru"), "invalid run identity")
    spec = next(s for s in schedule(handoff.config) if s.seed == request["seed"] and s.branch == request["branch"])
    require(re.fullmatch(rf"RUN_{spec.identity}_[0-9a-f]{{32}}", request.get("attempt_id", "")), "invalid attempt")
    expected = make_request(handoff, request["workspace"], spec, attempt_id=request["attempt_id"])
    require({k:v for k,v in request.items() if k not in ("evaluation_dir",)} == expected, "request differs from approved handoff")
    if "evaluation_dir" in request:
        require(re.fullmatch(r"eval_[0-9a-f]{32}", request["evaluation_dir"]), "invalid eval directory")
    return handoff.config


def train_worker(request, *, adapter=None, preflight_runner=run_preflight):
    validate_request(request)
    require_runtime()
    from .worker import RoBepAdapter, _run_worker
    adapter = adapter or RoBepAdapter(ExperimentConfig.from_mapping(request["config"], request["config_base"]).path("repository"))
    return _run_worker(request, adapter, preflight_runner=preflight_runner,
                       request_validator=validate_request, kind="PRODUCTION", fixture=False)


def finalizer(request, completion_path, **kwargs):
    validate_request(request)
    require_runtime()
    from .finalizer import _finalize
    return _finalize(request, completion_path, request_validator=validate_request, worker_kind="PRODUCTION",
                     artifact_kind="PRODUCTION", resource_kind="MEASURED", approval="approved-production", **kwargs)


def evaluation_worker(request, *, adapter=None):
    config = validate_request(request)
    require_runtime()
    from .worker import RoBepAdapter
    from .artifact_validator import safe_path, validate_checkpoint, validate_predictions
    from .finalizer import identity
    workspace = Path(request["workspace"])
    directory = workspace / request["attempt_id"]
    completion = read(safe_path(workspace, directory / "completion.json"))
    finalizer(request, directory / "completion.json")
    from .preflight import inspect_environment, validate_environment
    validate_environment(config.values, config.path("repository"), inspect_environment())
    checkpoint = completion["checkpoint"]
    require(read(safe_path(workspace, completion["checkpoint_lock"])) == checkpoint, "checkpoint lock mismatch")
    # Read/hash only; never create inputs, fall back to downloads or infer missing labels.
    for relative, checksum in request["manifest"]["evaluation_inputs"].items():
        target = config.path("data") / relative
        require(target.resolve().is_relative_to(config.path("data")) and sha256_file(target) == checksum,
                "evaluation input missing/changed")
    adapter = adapter or RoBepAdapter(config.path("repository"))
    require(getattr(adapter, "fixture_only", None) is False, "fixture evaluator forbidden")
    adapter.import_source()
    adapter.torch.set_num_threads(2)
    spec = next(s for s in schedule(config) if (s.seed,s.branch) == (request["seed"],request["branch"]))
    args = adapter.parse_args(planned_argv(spec)[3:])
    adapter.set_seed(spec.seed)
    model = adapter.make_model(args)
    provenance = {k:request[k] for k in ("seed", "branch", "configuration_hash")}
    provenance["source_sha"] = config.values["source_sha"]
    validate_checkpoint(workspace, checkpoint["path"], checkpoint["sha256"], model, checkpoint["provenance"], provenance,
                        reader=adapter.read_checkpoint)
    require(sum(p.numel() for p in model.parameters()) == spec.expected_n_params, "evaluation model count mismatch")
    # The threshold comes from the selected AUPRC checkpoint, never best MCC/test tuning.
    threshold = adapter.read_checkpoint(checkpoint["path"]).get("threshold")
    require(type(threshold) in (int,float) and 0 <= threshold <= 1, "checkpoint threshold missing")
    result = adapter.evaluate(model_path=Path(checkpoint["path"]), device_id=spec.device_id, radius=18.0,
                              threshold=threshold, k=7, split="test", encoder=args.encoder, verbose=False,
                              antigens=[tuple(p) for p in request["manifest"]["test"]])
    # Keep only primary metric and full precision predictions, not test-optimized binary metrics.
    result = {"probability_metrics": {"auprc": float(result["probability_metrics"]["auprc"])},
              "protein_results": result["protein_results"]}
    validate_predictions(result, protein_ids(request["manifest"]["test"]), expected_labels=request["manifest"]["test_labels"])
    require(sha256_file(checkpoint["path"]) == checkpoint["sha256"], "checkpoint changed during eval")
    require(adapter.torch.get_num_threads() == 2, "evaluation threads changed")
    envelope = {"artifact_kind": "PRODUCTION", **identity(request,"final_eval"), "worker_pid": os.getpid(),
                "status": "complete", "source_sha": config.values["source_sha"], "split": "test", "radius":18.0,"k":7,
                "checkpoint_hash": checkpoint["sha256"], "checkpoint_path": checkpoint["path"],
                "gpu_uuid":config.values["monitor"]["gpu_uuid"], "result":result}
    write(directory / request["evaluation_dir"] / "evaluation.json", envelope)
    return envelope


def launch(request, phase, *, executor=execute_process, monitor_factory=None):
    config = validate_request(request)
    require_runtime()
    from .monitor import make_monitor
    from .finalizer import identity
    require(phase in ("train", "final_eval"), "unknown worker phase")
    directory = Path(request["workspace"]) / request["attempt_id"]
    if phase == "final_eval": directory /= request["evaluation_dir"]
    path = directory / "request.json"
    require(not path.exists(), "attempt request already exists")
    write(path, request)
    # Use full UUID visibility: logical ordinal 0; require config to agree.
    require(config.values["device_id"] == 0, "UUID-scoped worker must use logical device 0")
    env = {**os.environ, **config.values["environment"], "CUDA_VISIBLE_DEVICES":config.values["monitor"]["gpu_uuid"],
           "PYTHONDONTWRITEBYTECODE":"1", "PYTHONIOENCODING":"utf-8",
           "PYTHONPATH":str(config.path("repository") / "src") + os.pathsep + str(config.path("repository"))}
    output = directory / ("train_resources.json" if phase == "train" else "resources.json")
    monitor = (monitor_factory or make_monitor)(config, identity(request,phase), output, env)
    return executor([sys.executable,"-B","-m","experiments.production",phase,str(path)], environment=env,
                    cwd=config.path("repository"), log_path=directory / "worker.log", timeout=config.values["timeout_sec"], monitor=monitor)


def parent_preflight(config, manifest):
    """Probe child startup environment without importing source/model in parent."""
    environment = {**os.environ, **config.values["environment"], "PYTHONDONTWRITEBYTECODE":"1",
                   "PYTHONPATH":str(config.path("repository")/"src") + os.pathsep + str(config.path("repository"))}
    def probe():
        outcome = subprocess.run([sys.executable,"-B","-c",
            "import json; from experiments.preflight import inspect_environment; print(json.dumps(inspect_environment()))"],
            env=environment,cwd=config.path("repository"),capture_output=True,text=True,check=True,timeout=30)
        return _loads(outcome.stdout)
    return run_preflight(config,manifest,environment_probe=probe)


class ProductionBackend:
    """Bindings for pipeline._run_pipeline; no second scheduling/state implementation."""
    def __init__(self, handoff, *, launcher=launch, adapter_factory=None, preflight=parent_preflight):
        from .worker import RoBepAdapter
        self.handoff, self.launcher = handoff, launcher
        self.adapter_factory = adapter_factory or RoBepAdapter
        self.preflight = preflight

    def prepare(self, config, workspace, source):
        require_runtime()
        require(config.values == self.handoff.config.values and source == self.handoff.source, "handoff drift")
        return config

    def request(self, workspace, spec):
        return make_request(self.handoff, workspace, spec)

    def train(self, request):
        from dataclasses import asdict
        outcome = self.launcher(request, "train")
        path = Path(request["workspace"]) / request["attempt_id"] / "completion.json"
        return {"outcome": asdict(outcome), "completion": read(path) if path.is_file() else None}

    def evaluate(self, request):
        return self.launcher(request, "final_eval")

    def _model(self, request):
        require_runtime()
        adapter = self.adapter_factory(self.handoff.config.path("repository"))
        require(getattr(adapter, "fixture_only", None) is False, "fixture model forbidden")
        adapter.import_source()
        adapter.torch.set_num_threads(2)
        spec = next(s for s in schedule(self.handoff.config) if (s.seed,s.branch) == (request["seed"],request["branch"]))
        return adapter, adapter.make_model(adapter.parse_args(planned_argv(spec)[3:]))

    def training_valid(self, workspace, state):
        from .artifact_validator import safe_path, validate_checkpoint
        from .finalizer import _validate_resources, identity
        directory = workspace / state["attempt_id"]
        request = read(directory / "request.json")
        finalizer(request, directory / "completion.json")
        completion = read(directory / "completion.json")
        adapter, model = self._model(request)
        checkpoint = completion["checkpoint"]
        provenance = {k:request[k] for k in ("seed","branch","configuration_hash")}
        provenance["source_sha"] = request["config"]["source_sha"]
        require(safe_path(workspace, checkpoint["path"]).is_relative_to(directory), "checkpoint from another attempt")
        validate_checkpoint(workspace, checkpoint["path"], checkpoint["sha256"], model, checkpoint["provenance"], provenance, reader=adapter.read_checkpoint)
        require(read(safe_path(workspace, completion["checkpoint_lock"])) == checkpoint, "checkpoint lock mismatch")
        resources = _validate_resources(read(directory / "train_resources.json"), identity(request,"train"),
                                        request["config"]["monitor"], kind="MEASURED")
        require(completion["worker_pid"] == resources["root_pid"], "training PID mismatch")
        return completion

    def finalize(self, workspace, state, manager=None, retry_void=False):
        directory = workspace / state["attempt_id"]
        evaluation = directory / state["evaluation_dir"]
        request = read(evaluation / "request.json")
        adapter, model = self._model(request)
        return finalizer(request, directory / "completion.json", evaluation_path=evaluation / "evaluation.json",
                         resource_paths={"train":directory / "train_resources.json", "final_eval":evaluation / "resources.json"},
                         model=model, checkpoint_reader=adapter.read_checkpoint, log_path=directory / "worker.log",
                         manager=manager, retry_void=retry_void)

    @staticmethod
    def artifacts_valid(record, workspace):
        from .artifact_validator import safe_path
        try:
            require(record.get("artifact_kind") == "PRODUCTION", "fixture result forbidden")
            for key in ("checkpoint", "protein_predictions", "completion", "resource_evidence"):
                require(sha256_file(safe_path(workspace, record[key+"_path"])) == record[key+"_hash"], "artifact changed")
            return True
        except (ValueError, KeyError, OSError, TypeError):
            return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train","final_eval"))
    parser.add_argument("request")
    args = parser.parse_args(argv)
    try:
        require_runtime()  # Fail before reading request/importing RoBep/writing any outputs.
        request = read(args.request)
        if args.phase == "train":
            completion = train_worker(request)
            write(Path(request["workspace"]) / request["attempt_id"] / "completion.json", completion)
            return completion["exit_code"]
        evaluation_worker(request)
        return 0
    except (ValueError, OSError, RealExecutionLocked) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__": raise SystemExit(main())
