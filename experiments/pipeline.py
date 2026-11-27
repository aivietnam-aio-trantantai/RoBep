"""Phase 5 acceptance pipeline: 30 guarded MOCK train processes, then 30 MOCK evals.

Uses Phase 2 scheduling/executor, Phase 3 worker, Phase 4 monitor/finalizer and the
unchanged collector. Production planning is read-only; real execution stays locked.
"""
from dataclasses import asdict
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

from .config import ExperimentConfig, load_config
from .preflight import require, sha256_file
from .artifact_validator import safe_path, validate_checkpoint
from .finalizer import finalize_fixture, identity, validate_resources, validate_finalized_artifacts
from .result_manager import ResultManager, ValidationError, _encode, _loads
from .run_experiments import (RealExecutionLocked, _check_workspace, _workspace_lock, execute_process,
                              launch_fixture_worker, schedule, verify_source, _write)
from .worker import GUARDS, HOOKS
from . import fixtures

REPO = Path(__file__).resolve().parents[1]
BEHAVIORS = {"success", "guard_fail", "guard_unverified", "cache_invalid", "params", "fingerprint",
             "exit", "timeout", "interrupt", "checkpoint_missing", "checkpoint_hash", "predictions_missing",
             "predictions_incomplete", "validation_metric", "resource_missing", "monitor_failure", "finalizer_reject"}


def _read(path):
    return _loads(Path(path).read_text(encoding="utf-8"))


def tool_hash():
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()


def tree_hashes(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name not in ("MOCK_seal.json", "PRODUCTION_seal.json", ".orchestrator.lock")}


def seal(workspace, domain="MOCK"):
    _write(workspace / f"{domain}_seal.json", {"artifact_kind": domain, "files": tree_hashes(workspace)})


def check_seal(workspace, domain="MOCK"):
    document = _read(workspace / f"{domain}_seal.json")
    require(document.get("artifact_kind") == domain and document.get("files") == tree_hashes(workspace),
            "workspace state/artifact tampering or unsealed interruption; preserve and inspect")


def status(workspace):
    workspace = Path(workspace).resolve()
    _check_workspace(workspace, REPO)
    check_seal(workspace)
    manager = ResultManager(workspace / "results")
    progress = manager.scan()
    states = [_read(p) for p in sorted((workspace / "state").glob("*_seed*.json"))]
    return {"artifact_kind": "MOCK_E2E", "workspace": str(workspace), "completed": len(progress.completed),
            "void": len(progress.voided), "train_complete": sum(s["phase"] == "train_complete" for s in states),
            "pending": len(progress.pending), "state": "complete" if progress.complete else "partial"}


def _request(profile, workspace, spec, source, behavior):
    return {"kind": "MOCK_PHASE3", "fixture_layout": "embedded", "approval_scope": "fixture-only",
            "branch": spec.branch, "seed": spec.seed, "attempt_id": f"MOCK_{spec.identity}_{uuid.uuid4().hex}",
            "workspace": str(workspace), "config_base": str(workspace), "config": profile.values,
            "configuration_hash": hashlib.sha256(_encode(profile.values)).hexdigest(),
            "manifest": _read(workspace / "MOCK_data_manifest.json"),
            "expected_repo_head": source["repo_head"], "behavior": behavior,
            "policies": {key: "approved-fixture" for key in HOOKS + ("train", "final_eval", "finalize")}}


def _load_request(workspace, state):
    return _read(safe_path(workspace, Path(state["attempt_id"]) / "request.json"))


def _training_valid(workspace, state):
    request = _load_request(workspace, state)
    directory = workspace / state["attempt_id"]
    completion = _read(directory / "completion.json")
    finalize_fixture(request, directory / "completion.json")  # common guard/provenance validation; no success
    checkpoint = completion["checkpoint"]
    model = fixtures.Model(request["branch"])
    validate_checkpoint(workspace, checkpoint["path"], checkpoint["sha256"], model,
                        checkpoint["provenance"], {**{k: request[k] for k in ("seed", "branch", "configuration_hash")},
                        "source_sha": request["config"]["source_sha"]}, reader=fixtures.read_checkpoint)
    require(_read(completion["checkpoint_lock"]) == checkpoint, "checkpoint lock changed")
    resources = validate_resources(_read(directory / "train_resources.json"), identity(request, "train"),
                                   request["config"]["monitor"])
    require(resources["root_pid"] == completion["worker_pid"], "training monitor PID mismatch")
    return completion


def _finalize(workspace, state, manager=None, retry_void=False):
    directory = workspace / state["attempt_id"]
    request = _read(directory / state["evaluation_dir"] / "request.json")
    return finalize_fixture(request, directory / "completion.json",
        evaluation_path=directory / state["evaluation_dir"] / "evaluation.json",
        resource_paths={"train": directory / "train_resources.json",
                        "final_eval": directory / state["evaluation_dir"] / "resources.json"},
        model=fixtures.Model(state["branch"]), checkpoint_reader=fixtures.read_checkpoint,
        log_path=directory / "worker.log", manager=manager, retry_void=retry_void)


def run_e2e(config, workspace, *, max_steps=None, retry_void=False, behaviors=None, worker_timeout=None,
            collector=None):
    return _run_pipeline(config, workspace, max_steps=max_steps, retry_void=retry_void, behaviors=behaviors,
                         worker_timeout=worker_timeout, collector=collector)


def _run_pipeline(config, workspace, *, max_steps=None, retry_void=False, behaviors=None, worker_timeout=None,
                  collector=None, backend=None):
    """Sequential two-phase fixture acceptance. max_steps limits process attempts, never seeds.

    No final evaluation until all 30 selected checkpoints are locked and validated.
    Successful train_complete resumes at eval; failed eval retry gets a new eval folder.
    Failed train retry gets a new attempt; all previous evidence remains on disk.
    """
    if backend:
        from .production import require_runtime
        require_runtime()
        require(not behaviors and worker_timeout is None, "fixture controls forbidden in production")
    domain = "PRODUCTION" if backend else "MOCK_E2E"
    evidence_domain = "PRODUCTION" if backend else "MOCK"
    record_domain = "PRODUCTION" if backend else "MOCK_PHASE4"
    prefix = "RUN" if backend else "MOCK"
    training_valid = backend.training_valid if backend else _training_valid
    finalize = backend.finalize if backend else _finalize
    workspace = Path(workspace).resolve()
    _check_workspace(workspace, config.path("repository"))
    require(max_steps is None or type(max_steps) is int and max_steps >= 0, "invalid max_steps")
    require(type(retry_void) is bool, "retry_void must be explicit bool")
    source = verify_source(config.path("repository"), config.values["source_sha"])
    specs = schedule(config)
    behaviors = behaviors or {}
    require(all(k in {s.identity for s in specs} and v in BEHAVIORS for k,v in behaviors.items()), "unknown fixture scenario")
    collector = Path(collector or config.path("repository") / "results/collect.py")
    fresh = not workspace.exists() or not any(workspace.iterdir())
    if not fresh:
        check_seal(workspace, evidence_domain)
        manifest = _read(workspace / ("PRODUCTION_pipeline.json" if backend else "MOCK_pipeline.json"))
        require(manifest["artifact_kind"] == domain and manifest["scientific_config"] == config.values and
                manifest["source"] == source and manifest["tool_hash"] == tool_hash(), "pipeline config/source/tooling drift")
    workspace.mkdir(parents=True, exist_ok=True)
    with _workspace_lock(workspace):
        if fresh:
            profile = backend.prepare(config, workspace, source) if backend else fixtures.prepare(config, workspace, source)
            _write(workspace / ("PRODUCTION_pipeline.json" if backend else "MOCK_pipeline.json"), {"artifact_kind": domain, "origin": str(workspace),
                "scientific_config": config.values, "source": source, "tool_hash": tool_hash()})
            _write(workspace / "events.json", {"artifact_kind": evidence_domain, "events": []})
            if not backend: (workspace / "fixture_entry.py").write_text("from experiments.fixtures import make_fixture\n", encoding="utf-8")
        else:
            profile = config if backend else load_config(workspace / "MOCK_config.json")
        config_hash = hashlib.sha256(_encode(profile.values)).hexdigest()
        manager = ResultManager(workspace / "results", expected={"artifact_kind": record_domain,
            "configuration_hash": config_hash, "commit_sha": source["source_sha"], "repo_head": source["repo_head"],
            "runner_hash": tool_hash()}, expected_val_splits={int(k): v for k,v in profile.values["val_split_fp_by_seed"].items()})
        states = {}
        steps, skipped = 0, 0
        events = _read(workspace / "events.json")
        def event(name, **data):
            events["events"].append({"event": name, **data})
            _write(workspace / "events.json", events)
        def save(state):
            states[state["identity"]] = state
            _write(workspace / "state" / f"{state['identity']}.json", state)
        def finish(state="partial", reason=None):
            result = {"artifact_kind": domain, "workspace": str(workspace), "state": state,
                      "steps": steps, "skipped": skipped, "completed": len(manager.scan().completed),
                      "train_complete": sum(s["phase"] == "train_complete" for s in states.values()), "reason": reason}
            _write(workspace / "progress.json", result)
            seal(workspace, evidence_domain)
            return result
        def collect():
            result = manager.collect(collector)
            event("collector", state=result.state, count=len(manager.scan().completed))
            return result.state not in ("data_error", "collector_error")
        def fail(state, exc):
            state.update(phase="failed", reason=str(exc))
            save(state)
            manager.save_void(state["branch"], state["seed"], str(exc),
                replace_void=retry_void or state.get("retry_authorized", False),
                metadata={"artifact_kind": domain, "attempt_id": state["attempt_id"], "stage": state["stage"]})
            collect()
            return finish("failed", str(exc))
        progress = manager.scan()
        require(not progress.has_errors, "invalid canonical records; preserve and inspect")
        # Validate every saved state/artifact before executing anything new.
        for spec in specs:
            path = workspace / "state" / f"{spec.identity}.json"
            if not path.exists():
                require((spec.branch, spec.seed) not in progress.completed, "success state missing")
                continue
            state = _read(path)
            require(state.get("artifact_kind") == domain and state.get("identity") == spec.identity and
                    state.get("branch") == spec.branch and state.get("seed") == spec.seed and
                    state.get("configuration_hash") == config_hash and
                    re.fullmatch(rf"{prefix}_{spec.identity}_[0-9a-f]{{32}}", state.get("attempt_id", "")) and
                    state.get("phase") in ("running", "train_complete", "failed", "success"), "state identity corrupt")
            states[spec.identity] = state
            if state["phase"] == "running":
                return fail(state, "MOCK stale running attempt: explicit retry required")
            if (spec.branch, spec.seed) in progress.completed:
                record = progress.completed[(spec.branch, spec.seed)]
                require((backend.artifacts_valid(record, workspace) if backend else validate_finalized_artifacts(record, workspace)), "success artifact invalid")
                require(finalize(workspace, state)["record"] == record, "success evidence/provenance mismatch")
                skipped += 1
            elif state["phase"] in ("train_complete", "success"):
                require(state["phase"] != "success", "canonical success missing")
                training_valid(workspace, state)
            elif state["phase"] == "failed" and not retry_void:
                return finish("retry_required", state.get("reason"))
        if not collect(): return finish("collector_error")
        for spec in specs:
            state = states.get(spec.identity)
            if state and (state["phase"] in ("success", "train_complete") or state.get("stage") == "final_eval"):
                continue
            if max_steps is not None and steps >= max_steps: return finish()
            if state:
                _write(workspace / "history" / f"{spec.identity}_{uuid.uuid4().hex}.json", state)
            request = (backend.request(workspace, spec) if backend else
                       _request(profile, workspace, spec, source, behaviors.get(spec.identity, "success")))
            state = {"artifact_kind": domain, "identity": spec.identity, **identity(request),
                     "phase": "running", "stage": "train", "retry_authorized": retry_void}
            save(state); steps += 1
            try:
                rows = backend.preflight(profile, request["manifest"]) if backend else fixtures.preflight(request)(profile, request["manifest"])
                _write(workspace / "preflight" / f"{request['attempt_id']}.json", {"artifact_kind": evidence_domain, "checks": rows})
                require(all(r["status"] == "PASS" for r in rows.values()), "parent preflight failed/unverified")
                def executor(argv, **kw):
                    if worker_timeout is not None: kw["timeout"] = worker_timeout
                    return execute_process(argv, **kw)
                result = (backend.train(request) if backend else
                    launch_fixture_worker(request, workspace / "fixture_entry.py", executor=executor,
                    monitor_factory=lambda i,p: fixtures.monitor_factory(i,p,request["behavior"])))
                require(result["outcome"]["state"] == "exited" and result["outcome"]["returncode"] == 0 and
                        result["completion"] is not None and result["completion"]["phase"] == "train_complete",
                        f"worker failed: {result['outcome']}")
                if request.get("behavior") == "checkpoint_hash":
                    Path(result["completion"]["checkpoint"]["path"]).write_bytes(b"MOCK corrupted checkpoint")
                training_valid(workspace, state)
                state.update(phase="train_complete")
                save(state); event("checkpoint_locked", identity=spec.identity, attempt_id=request["attempt_id"])
            except (Exception, KeyboardInterrupt) as exc:
                return fail(state, exc)
        # Global two-phase barrier. Revalidate ALL selected checkpoints, including resumed successes.
        barrier = {}
        for spec in specs:
            state = states[spec.identity]
            completion = training_valid(workspace, state)
            barrier[spec.identity] = {"attempt_id": state["attempt_id"], "sha256": completion["checkpoint"]["sha256"]}
        event("all_checkpoints_locked", checkpoints=barrier)
        for spec in specs:
            state = states[spec.identity]
            if state["phase"] == "success": continue
            if max_steps is not None and steps >= max_steps: return finish()
            if state["phase"] == "failed" and not retry_void: return finish("retry_required")
            # Each eval retry preserves its old directory and resource evidence.
            evaluation_dir = "eval_" + uuid.uuid4().hex
            state.update(phase="running", stage="final_eval", evaluation_dir=evaluation_dir)
            state["retry_authorized"] = retry_void or state.get("retry_authorized", False)
            save(state); steps += 1
            directory = workspace / state["attempt_id"] / evaluation_dir
            request = _load_request(workspace, state)
            request.update(evaluation_dir=evaluation_dir)
            if not backend:
                request.update(behavior=behaviors.get(spec.identity, "success"))
                _write(directory / "request.json", request)
            try:
                if backend:
                    outcome = backend.evaluate(request)
                else:
                    monitor = fixtures.monitor_factory(identity(request, "final_eval"), directory / "resources.json", request["behavior"])
                    outcome = execute_process([sys.executable, "-B", "-m", "experiments.fixtures", str(directory / "request.json")],
                        environment={**os.environ, **profile.values["environment"], "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"},
                        cwd=REPO, log_path=directory / "worker.log", timeout=worker_timeout or profile.values["timeout_sec"], monitor=monitor)
                require(outcome.state == "exited" and outcome.returncode == 0, "final eval process failed")
                if request.get("behavior") in ("resource_missing", "finalizer_reject"):
                    resource = _read(directory / "resources.json")
                    resource["peak_vram_mib" if request.get("behavior") == "resource_missing" else "attempt_id"] = None
                    _write(directory / "resources.json", resource)
                finalize(workspace, state, manager, state["retry_authorized"])
                state.update(phase="success")
                save(state); event("success", identity=spec.identity, attempt_id=state["attempt_id"])
            except (Exception, KeyboardInterrupt) as exc:
                return fail(state, exc)
            if not collect(): return finish("collector_error")
        manager.require_report()
        return finish("complete")


def restore_workspace(source, destination, *, collector=REPO / "results/collect.py"):
    """Verified local copy + audited path rebasing, not a Kaggle storage service.

    Config paths are relative so configuration identity remains unchanged. Original
    JSON evidence is archived before rebasing absolute artifact paths and linked hashes.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    _check_workspace(source, REPO); _check_workspace(destination, REPO)
    require(not source.is_relative_to(destination) and not destination.is_relative_to(source), "overlapping restore roots")
    require(not destination.exists() or not any(destination.iterdir()), "restore destination must be empty")
    require(not (source / ".orchestrator.lock").exists(), "cannot restore active workspace")
    check_seal(source)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    check_seal(destination)
    history = destination / "restore_history" / uuid.uuid4().hex
    originals = [p for p in destination.rglob("*.json") if "restore_history" not in p.relative_to(destination).parts]
    def rebase(value):
        if isinstance(value, str) and (value == str(source) or value.startswith(str(source) + os.sep)):
            return str(destination) + value[len(str(source)):]
        if isinstance(value, list): return [rebase(v) for v in value]
        if isinstance(value, dict): return {k: rebase(v) for k,v in value.items()}
        return value
    for path in originals:
        target = history / path.relative_to(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if path.name != "MOCK_seal.json": _write(path, rebase(_read(path)))
    for path in destination.glob("MOCK_*/resource_evidence.json"):
        bundle = _read(path)
        for entry in bundle["source_files"].values(): entry["sha256"] = sha256_file(entry["path"])
        _write(path, bundle)
    for path in (destination / "results/runs").glob("*.json"):
        record = _read(path)
        if record.get("status") != "success": continue
        for field, digest in (("completion_path", "completion_hash"), ("protein_predictions_path", "protein_predictions_hash"),
                              ("resource_evidence_path", "resource_evidence_hash")):
            record[digest] = sha256_file(record[field])
        _write(path, record)
    _write(history / "restore_audit.json", {"artifact_kind": "MOCK", "source": str(source),
        "destination": str(destination), "original_seal_sha256": sha256_file(source / "MOCK_seal.json"),
        "operation": "verified copy; archive originals; rebase paths; recompute dependent hashes"})
    result = ResultManager(destination / "results").collect(collector)
    require(result.state not in ("data_error", "collector_error"), "restore collector failed")
    seal(destination)
    return status(destination)


PRODUCTION_REQUIREMENTS = ("configuration", "source", "dataset_cache", "environment", "runtime_hooks",
                           "evaluation_policy", "resource_policy", "runtime_acceptance")


def production_plan(config, evidence, *, bindings=None):
    """Read-only production wiring acceptance. Never calls adapters or execution services.

    Phase 6 must provide trusted approved evidence bound to config/source and implement
    the production request/finalizer boundary using the common validators. A fixture
    approval is explicitly insufficient. Even a complete checklist cannot open Phase 5.
    """
    from .worker import RoBepAdapter
    from .monitor import make_monitor
    configuration_hash = hashlib.sha256(_encode(config.values)).hexdigest()
    blockers = list(config.unresolved())
    for name in PRODUCTION_REQUIREMENTS:
        row = evidence.get(name, {})
        if not (row.get("scope") == "production" and row.get("status") == "approved" and
                row.get("approval_id") and row.get("configuration_hash") == configuration_hash and
                row.get("source_sha") == config.values["source_sha"]):
            blockers.append(name)
    monitor_policy = config.values.get("monitor", {})
    if any(monitor_policy.get(k) != "approved-production" for k in ("resource_policy", "duration_policy")):
        blockers.append("production resource/duration approval declaration")
    services = bindings or {"adapter": RoBepAdapter, "executor": execute_process, "monitor": make_monitor,
                             "source_verifier": verify_source, "checkpoint_validator": validate_checkpoint,
                             "resource_validator": validate_resources, "result_manager": ResultManager}
    require(all(callable(v) for v in services.values()), "production services must be lazy callables")
    require({"adapter", "executor", "monitor", "source_verifier", "checkpoint_validator",
             "resource_validator", "result_manager"} <= set(services), "production service contract incomplete")
    try:
        audit = services["source_verifier"](config.path("repository"), config.values["source_sha"])
        require(audit.get("source_sha") == config.values["source_sha"], "source audit mismatch")
    except Exception as exc:
        blockers.append(f"source audit: {exc}")
    return {"mode": "production-plan", "executable": False, "phase_lock": "PHASE5_REAL_LOCKED",
            "blockers": blockers, "services": sorted(services), "configuration_hash": configuration_hash,
            "remaining_bindings": ["trusted production approval loader", "production worker request boundary",
                                   "production final evaluation process", "production finalizer entry and artifact routing"]}


def run_production(config, evidence, *, bindings=None):
    plan = production_plan(config, evidence, bindings=bindings)
    raise RealExecutionLocked(f"{plan['phase_lock']}: {plan['blockers']}; Phase 6 runtime acceptance required")


def run_handoff(bundle_path, bundle_sha256, workspace, *, max_steps=None, retry_void=False):
    from .production import load_handoff, require_runtime, ProductionBackend
    require_runtime()
    handoff = load_handoff(bundle_path, bundle_sha256)
    return _run_pipeline(handoff.config, workspace, max_steps=max_steps, retry_void=retry_void,
                         backend=ProductionBackend(handoff))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--bundle")
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--mode", choices=("mock", "progress", "restore", "production-plan", "handoff-check", "real"), default="mock")
    parser.add_argument("--restore-from")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--retry-void", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.mode == "real":
            output = run_handoff(args.bundle, args.bundle_sha256, args.workspace, max_steps=args.max_steps, retry_void=args.retry_void)
        elif args.mode == "handoff-check":
            from .production import load_handoff, LOCK
            h = load_handoff(args.bundle, args.bundle_sha256)
            output = {"mode":"handoff-check", "executable":False, "phase_lock":LOCK, "configuration_hash":hashlib.sha256(_encode(h.config.values)).hexdigest()}
        elif args.mode == "progress": output = status(args.workspace)
        elif args.mode == "restore": output = restore_workspace(args.restore_from, args.workspace)
        else:
            require(args.config is not None, "--config required")
            config = load_config(args.config)
            output = (production_plan(config, {}) if args.mode == "production-plan" else
                      run_e2e(config, args.workspace, max_steps=args.max_steps, retry_void=args.retry_void))
        print(_encode(output).decode("utf-8"))
        return 0 if output.get("state", "partial") in ("partial", "complete") else 1
    except (ValueError, OSError, RealExecutionLocked) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__": raise SystemExit(main())
