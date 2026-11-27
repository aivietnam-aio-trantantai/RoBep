"""Phase 4 fixture-only finalization. No training/evaluation or real success writes."""
from datetime import datetime
import hashlib
import math
from pathlib import Path

from .artifact_validator import safe_path, validate_checkpoint, validate_predictions
from .config import monitor_config
from .monitor import DURATION_POLICY, METHOD, MIB
from .preflight import fingerprint, protein_ids, require, sha256_file
from .result_manager import ResultManager, _atomic_write, _encode, _loads, validate_run
from .worker import GUARDS, validate_request


def _read(workspace, path):
    return _loads(safe_path(workspace, path).read_text(encoding="utf-8"))


def _number(value, label, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value) and
            (value > 0 if positive else value >= 0), f"invalid/missing {label}")
    return value


def _stamp(value):
    date = datetime.fromisoformat(value)
    require(date.tzinfo is not None and date.utcoffset() is not None, "timestamp requires timezone")
    return date


def identity(request, phase=None):
    result = {k: request[k] for k in ("branch", "seed", "attempt_id", "configuration_hash")}
    if phase is not None:
        result["phase"] = phase
    return result


def match_identity(payload, expected):
    for key, value in expected.items():
        require(type(payload.get(key)) is type(value) and payload[key] == value,
                f"evidence identity mismatch: {key}")


def validate_resources(payload, expected, policy):
    return _validate_resources(payload, expected, policy, kind="MOCK_PHASE4")


def _validate_resources(payload, expected, policy, *, kind):
    """Recompute peaks from same-sample per-PID totals; reject stale/missing evidence."""
    match_identity(payload, expected)
    require(payload.get("kind") == kind, f"resource domain mismatch: expected {kind}")
    require(payload.get("measurement_status") == "complete" and payload.get("errors") == [],
            "resource measurement unavailable/incomplete")
    require(payload.get("resource_method") == METHOD and payload.get("duration_policy") == DURATION_POLICY,
            "resource/duration method mismatch")
    require(payload.get("process_outcome") == {"state": "exited", "returncode": 0},
            "worker phase did not exit successfully")
    require(payload.get("monitor_interval_sec") == policy["interval_sec"], "sampling interval mismatch")
    gpu = payload.get("gpu") or {}
    require(gpu.get("uuid") == policy["gpu_uuid"] and bool(gpu.get("name")), "GPU identity mismatch")
    start, finish = _stamp(payload["started_timestamp"]), _stamp(payload["finished_timestamp"])
    require(finish >= start, "phase timestamps reversed")
    begin = _number(payload.get("started_monotonic"), "monotonic start")
    end = _number(payload.get("finished_monotonic"), "monotonic end")
    duration = _number(payload.get("duration_sec"), "duration", positive=True)
    require(end >= begin and math.isclose(end - begin, duration, rel_tol=1e-12, abs_tol=1e-9),
            "duration does not match monotonic boundaries")
    samples = payload.get("samples")
    require(isinstance(samples, list) and samples and type(payload.get("monitor_samples")) is int and
            len(samples) == payload["monitor_samples"], "no valid samples or sample count mismatch")
    ram, vram, seen_gpu = [], [], set()
    previous = -1
    for row in samples:
        elapsed = _number(row.get("elapsed_sec"), "sample time")
        require(previous <= elapsed <= duration, "sample outside execution window")
        previous = elapsed
        pids = row.get("processes", {})
        for total_key, map_key, target in (("ram_bytes", "rss_by_pid", ram),
                                           ("vram_bytes", "vram_by_pid", vram)):
            total, values = row.get(total_key), row.get(map_key, {})
            if total is None:
                require(not values, "partial resource sample")
                continue
            _number(total, total_key)
            require(isinstance(values, dict) and set(values) <= set(pids) and bool(pids),
                    "sample contains unrelated process")
            if total_key == "ram_bytes":
                require(set(values) == set(pids), "RAM sample missing process")
            else:
                seen_gpu.update(values)
            require(all(type(v) is int and v >= 0 for v in values.values()) and sum(values.values()) == total,
                    "per-PID sum differs from sample")
            target.append(total / MIB)
    require(bool(ram) and bool(vram) and bool(seen_gpu), "no valid RAM/VRAM or no observed worker GPU process")
    require(max(ram) == payload.get("peak_ram_mib") and max(vram) == payload.get("peak_vram_mib"),
            "sampled peak mismatch")
    return payload


def finalize_fixture(request, completion_path, **kwargs):
    return _finalize(request, completion_path, **kwargs)


def _finalize(request, completion_path, *, evaluation_path=None, resource_paths=None,
                     model=None, checkpoint_reader=None, log_path=None, manager=None, retry_void=False,
                     request_validator=validate_request, worker_kind="MOCK_PHASE3",
                     artifact_kind="MOCK_PHASE4", resource_kind="MOCK_PHASE4",
                     approval="approved-fixture"):
    """Validate persisted evidence, publish MOCK success only outside the project.

    No final evaluation -> train_complete, no write. Missing/invalid evidence raises
    ValidationError; existing records are preserved by ResultManager. Caller may save void.
    """
    config = request_validator(request)
    require(request.get("policies", {}).get("finalize") == approval, "finalization policy unresolved")
    policy = monitor_config(config.values.get("monitor"))
    require(policy["resource_policy"] == policy["duration_policy"] == approval and
            policy["gpu_uuid"] is not None, "measurement approval/UUID unresolved")
    workspace = Path(request["workspace"]).resolve()
    from .run_experiments import _check_workspace
    _check_workspace(workspace, Path(__file__).resolve().parents[1])
    if manager is not None:
        require(manager.root.resolve().is_relative_to(workspace), "MOCK results outside workspace")
    completion = _read(workspace, completion_path)
    match_identity(completion, identity(request))
    require(completion.get("kind") == worker_kind and completion.get("phase") == "train_complete" and
            completion.get("exit_code") == 0, "invalid worker completion")
    guards = completion.get("guards", {})
    require(set(guards) == set(GUARDS) and all(g.get("status") == "PASS" for g in guards.values()),
            "seven guards must PASS")
    preflight = completion.get("preflight", {})
    require(set(preflight) == {"source", "paths", "train_hash", "cache", "environment", "reference"} and
            all(row.get("status") == "PASS" for row in preflight.values()), "preflight incomplete")
    source = preflight["source"]["observed"]
    require(source.get("source_sha") == config.values["source_sha"] and
            source.get("repo_head") == request.get("expected_repo_head") and
            source.get("repo_head") is not None, "source provenance mismatch")
    observed_environment = preflight["environment"]["observed"]
    for key, expected in config.values["versions"].items():
        require(expected is not None and observed_environment.get(key) == expected, "environment mismatch")
    from .preflight import validate_environment
    validate_environment(config.values, config.path("repository"), observed_environment)
    train = guards["train_hash"]["observed"]
    require(train.get("train_hash") == config.values["train_hash"] and
            train.get("n_antigens") == config.values["n_antigens"] and
            train == preflight["train_hash"]["observed"], "train provenance mismatch")
    require(guards["cache"]["observed"] == preflight["cache"]["observed"], "cache guard evidence differs")
    cache_manifest = request["manifest"]["cache"]
    require(hashlib.sha256(_encode(cache_manifest)).hexdigest() == config.values["cache_hash"],
            "cache manifest provenance mismatch")
    for split in ("train", "test"):
        cache = guards["cache"]["observed"][split]
        approved_cache = cache_manifest["files"][split]
        require(cache["sha256"] == approved_cache["sha256"] and
                cache["num_samples"] == approved_cache["num_samples"] and
                set(cache["antigens"]) == set(protein_ids(approved_cache["antigens"])), "cache provenance mismatch")
    fp = guards["fingerprint"]["observed"]
    require(fp.get("split_fp") == config.values["split_fp"] == preflight["reference"]["observed"] and
            fp.get("python") == observed_environment["python"] and
            fp.get("val_split_fp") == (config.values["val_split_fp_by_seed"] or {}).get(str(request["seed"])) and
            fp.get("val_split_fp") == fingerprint(fp.get("validation_proteins", [])), "fingerprint mismatch")
    require(guards["threads"]["observed"] == 2, "CPU thread evidence mismatch")
    datasets = guards["dataset"]["observed"]
    require(datasets.get("actual_batch_checked") is True, "actual batch evidence missing")
    actual_ids = {}
    for split in ("train", "val", "test"):
        row = datasets[split]
        actual_ids[split] = set(row["protein_ids"])
        require(type(row["graphs"]) is int and row["graphs"] > 0 and
                len(actual_ids[split]) == row["antigens"] > 0, "actual dataset evidence invalid")
    require(not actual_ids["train"] & actual_ids["val"] and
            not (actual_ids["train"] | actual_ids["val"]) & actual_ids["test"] and
            (actual_ids["train"] | actual_ids["val"]) <= set(train["train"]) and
            actual_ids["test"] <= set(train["test"]) and
            actual_ids["val"] == set(fp["validation_proteins"]), "actual split evidence mismatch")
    loads = guards["load_only"]["observed"]
    require(len(loads) == 2 and {e.get("split") for e in loads} == {"train", "test"} and
            all(e.get("event") == "load" for e in completion.get("cache_events", [])) and
            loads == completion.get("cache_events"), "load-only evidence invalid")
    if evaluation_path is None:
        return {"phase": "train_complete", "canonical_success": False}
    require(model is not None and callable(checkpoint_reader), "model integrity reader required")
    checkpoint = completion["checkpoint"]
    checkpoint_path = safe_path(workspace, checkpoint["path"])
    require(checkpoint_path.is_relative_to(workspace / request["attempt_id"]), "checkpoint from another attempt")
    provenance = {**{k: request[k] for k in ("seed", "branch", "configuration_hash")},
                  "source_sha": config.values["source_sha"]}
    verified = validate_checkpoint(workspace, checkpoint_path, checkpoint["sha256"], model,
                                   checkpoint["provenance"], provenance, reader=checkpoint_reader)
    require(verified == checkpoint == _read(workspace, completion["checkpoint_lock"]), "checkpoint lock mismatch")
    require(sum(p.numel() for p in model.parameters()) == config.values["expected_n_params"][request["branch"]] ==
            guards["model"]["observed"]["n_params"], "model count mismatch")
    require(model.get_config() == guards["model"]["observed"]["config"], "model config evidence differs")
    evaluation = _read(workspace, evaluation_path)
    match_identity(evaluation, identity(request, "final_eval"))
    require(evaluation.get("artifact_kind") == artifact_kind and evaluation.get("status") == "complete" and
            evaluation.get("source_sha") == config.values["source_sha"] and evaluation.get("split") == "test" and
            evaluation.get("radius") == 18.0 and evaluation.get("k") == 7 and
            evaluation.get("checkpoint_hash") == checkpoint["sha256"] and
            safe_path(workspace, evaluation["checkpoint_path"]) == checkpoint_path and
            evaluation.get("gpu_uuid") == policy["gpu_uuid"], "final eval provenance mismatch")
    expected_ids = protein_ids(request["manifest"]["test"])
    expected_labels = request["manifest"].get("test_labels")
    require(isinstance(expected_labels, dict) and set(expected_labels) == set(expected_ids), "test labels manifest missing")
    predictions = validate_predictions(evaluation["result"], expected_ids, expected_labels=expected_labels)
    require(isinstance(resource_paths, dict) and set(resource_paths) == {"train", "final_eval"},
            "both phase resource evidence required")
    resources = {phase: _validate_resources(_read(workspace, path), identity(request, phase), policy, kind=resource_kind)
                 for phase, path in resource_paths.items()}
    require(type(completion.get("worker_pid")) is int and completion["worker_pid"] == resources["train"]["root_pid"] and
            type(evaluation.get("worker_pid")) is int and evaluation["worker_pid"] == resources["final_eval"]["root_pid"],
            "resource evidence belongs to another worker PID")
    require(_stamp(resources["final_eval"]["started_timestamp"]) >= _stamp(resources["train"]["finished_timestamp"]),
            "execution phases overlap")
    require(resources["train"]["gpu"] == resources["final_eval"]["gpu"], "GPU changed between phases")
    log = safe_path(workspace, log_path)
    bundle_path = safe_path(workspace, Path(request["attempt_id"]) / "resource_evidence.json", must_exist=False)
    bundle = {"artifact_kind": artifact_kind, **identity(request), "phases": resources,
              "source_files": {k: {"path": str(safe_path(workspace, p)), "sha256": sha256_file(safe_path(workspace, p))}
                               for k, p in resource_paths.items()}}
    # Recomputed from verified samples: peaks MAX across phases, durations SUM; no waiting gap.
    record = {"status": "success", "artifact_kind": artifact_kind, **identity(request),
        "commit_sha": config.values["source_sha"], "repo_head": source["repo_head"],
        "train_hash": config.values["train_hash"], "patch_hash": config.values["patch_hash"],
        "split_fp": fp["split_fp"], "val_split_fp": fp["val_split_fp"],
        "n_antigens": config.values["n_antigens"], "n_params": guards["model"]["observed"]["n_params"],
        "cpu_threads": 2, "ran_parallel": False, "auprc": predictions["auprc"],
        "python_version": observed_environment["python"], "torch_version": observed_environment["torch"],
        "torch_geometric_version": observed_environment["torch_geometric"], "esm_version": observed_environment["esm"],
        "gpu_name": resources["train"]["gpu"]["name"], "gpu_uuid": policy["gpu_uuid"],
        "peak_ram_mib": max(r["peak_ram_mib"] for r in resources.values()),
        "peak_vram_mib": max(r["peak_vram_mib"] for r in resources.values()),
        "duration_sec": sum(r["duration_sec"] for r in resources.values()),
        "train_duration_sec": resources["train"]["duration_sec"],
        "eval_duration_sec": resources["final_eval"]["duration_sec"],
        "started_timestamp": resources["train"]["started_timestamp"],
        "timestamp": resources["final_eval"]["finished_timestamp"],
        "finished_timestamp": resources["final_eval"]["finished_timestamp"],
        "monitor_interval_sec": policy["interval_sec"],
        "monitor_samples": sum(r["monitor_samples"] for r in resources.values()),
        "resource_method": METHOD, "duration_policy": DURATION_POLICY,
        "resource_evidence_path": str(bundle_path), "resource_evidence_hash": hashlib.sha256(_encode(bundle)).hexdigest(),
        "checkpoint_path": str(checkpoint_path), "checkpoint_hash": checkpoint["sha256"],
        "protein_predictions_path": str(safe_path(workspace, evaluation_path)),
        "protein_predictions_hash": sha256_file(safe_path(workspace, evaluation_path)),
        "log_path": str(log), "completion_path": str(safe_path(workspace, completion_path)),
        "completion_hash": sha256_file(safe_path(workspace, completion_path)),
        "runner_hash": hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()}
    validate_run(record)
    if bundle_path.exists():
        require(bundle_path.read_bytes() == _encode(bundle), "existing resource bundle differs")
    else:
        _atomic_write(bundle_path, _encode(bundle))
    if manager is not None:
        manager.save_success(record, replace_void=retry_void)
    return {"phase": "success", "canonical_success": True, "artifact_kind": artifact_kind, "record": record}


def validate_finalized_artifacts(record, workspace):
    """Resume callback: recheck bound artifacts; manager still checks schema/invariants."""
    try:
        require(record.get("artifact_kind") == "MOCK_PHASE4", "fixture records only")
        for path, digest in (("checkpoint_path", "checkpoint_hash"),
                             ("protein_predictions_path", "protein_predictions_hash"),
                             ("completion_path", "completion_hash"),
                             ("resource_evidence_path", "resource_evidence_hash")):
            require(sha256_file(safe_path(workspace, record[path])) == record[digest], "resume artifact changed")
        return True
    except (ValueError, OSError, KeyError, TypeError):
        return False
