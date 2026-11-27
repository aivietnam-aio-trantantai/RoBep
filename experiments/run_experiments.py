"""Phase 2 scheduler and isolated MOCK orchestration. Real execution is locked."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from .config import ExperimentConfig, PINNED_SHA, load_config
from .result_manager import (ConflictError, ResultManager, ValidationError,
                             _atomic_write, _encode, _loads, validate_run)

BLOCKERS = ["Phase 3 worker/guards are fixture-tested only; real runtime is unverified.",
            "Monitor/finalizer are fixture-tested; real GPU/Kaggle acceptance and approvals remain unresolved.",
            "Direct main.py execution is forbidden: trainer sets 12 threads and evaluates test.",
            "Test evaluation policy and scientific manifests must be approved separately."]
BEHAVIORS = ("success", "failure", "timeout", "missing", "invalid_json", "wrong_params",
             "wrong_fingerprint", "interrupt", "train_complete")


class RealExecutionLocked(RuntimeError):
    pass


@dataclass(frozen=True)
class RunSpec:
    branch: str
    seed: int
    device_id: int
    expected_n_params: int
    identity: str


def schedule(config: ExperimentConfig) -> list[RunSpec]:
    config = ExperimentConfig.from_mapping(config.values, config.base_dir)
    return [RunSpec(branch, seed, config.values["device_id"],
                    config.values["expected_n_params"][branch], f"{branch}_seed{seed:02d}")
            for seed in config.values["seeds"] for branch in config.values["branches"]]


def planned_argv(spec: RunSpec) -> list[str]:
    argv = [sys.executable, "-u", "main.py", "--mode", "train", "--val",
            "--k_list", "7", "--radii", "18", "--seed", str(spec.seed),
            "--device_id", str(spec.device_id)]
    if spec.branch == "bigru":
        argv.append("--use_region_gru")
    return argv


def dry_run(config: ExperimentConfig) -> dict:
    """No filesystem writes, subprocesses, dataset/model imports or execution."""
    return {"mode": "dry-run", "executable": False, "blockers": BLOCKERS,
            "unresolved": config.unresolved(), "source_verification": "not run in dry-run",
            "runs": [{**asdict(spec), "argv": planned_argv(spec),
                      "environment": dict(config.values["environment"])} for spec in schedule(config)]}


def verify_source(repository: str | Path, sha: str = PINNED_SHA) -> dict:
    """Read-only Git audit, including staged, unstaged and ignored untracked source."""
    repository = Path(repository).resolve()

    def git(*args):
        result = subprocess.run(["git", "-C", str(repository), *args], capture_output=True,
                                text=True, encoding="utf-8", timeout=30)
        if result.returncode:
            raise ValidationError(f"source verification failed: git {' '.join(args)}\n"
                                  f"{result.stdout}{result.stderr}")
        return result.stdout.strip()

    if not isinstance(sha, str) or len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
        raise ValidationError("source SHA must be full lowercase hex")
    git("cat-file", "-e", sha + "^{commit}")
    head = git("rev-parse", "HEAD")
    git("diff", "--exit-code", sha, "HEAD", "--", "src/", "main.py")
    git("diff", "--exit-code", "HEAD", "--", "src/", "main.py")
    # Deliberately omit --exclude-standard: pattern '*' must not hide Python source.
    untracked = git("ls-files", "--others", "--", "src/", "main.py")
    if untracked:
        raise ValidationError(f"untracked source requires inspection:\n{untracked}")
    return {"source_sha": sha, "repo_head": head, "repository": str(repository)}


@dataclass(frozen=True)
class ProcessOutcome:
    state: str  # exited, timeout, interrupted, launch_error
    returncode: int | None
    detail: str = ""


def _stop_process(process: subprocess.Popen) -> None:
    if os.name == "nt":
        if process.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


def execute_process(argv: list[str], *, environment: dict, cwd: Path,
                    log_path: Path, timeout: float, monitor=None) -> ProcessOutcome:
    """Future worker boundary. Output goes directly to disk, never a PIPE."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        if monitor is not None:
            monitor.begin()
        deadline = time.monotonic() + timeout
        try:
            process = subprocess.Popen(argv, cwd=cwd, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       shell=False, **options)
        except OSError as exc:
            outcome = ProcessOutcome("launch_error", None, str(exc))
            if monitor is not None:
                monitor.error("process", exc)
                monitor.finish(outcome)
            return outcome
        outcome = ProcessOutcome("launch_error", None, "executor did not complete")
        try:
            if monitor is not None:
                monitor.start(process.pid)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    code = process.wait(timeout=min(remaining, monitor.interval_sec) if monitor else remaining)
                    break
                except subprocess.TimeoutExpired:
                    if monitor is None or time.monotonic() >= deadline:
                        raise
                    monitor.sample()
            outcome = ProcessOutcome("interrupted" if code in (130, -signal.SIGINT) else "exited", code)
        except subprocess.TimeoutExpired:
            _stop_process(process)
            outcome = ProcessOutcome("timeout", process.returncode, "worker timeout")
        except KeyboardInterrupt:
            _stop_process(process)
            outcome = ProcessOutcome("interrupted", process.returncode, "parent interrupted")
        finally:
            try:
                if process.poll() is None:
                    _stop_process(process)
            finally:
                try:
                    if monitor is not None:
                        monitor.finish(outcome)
                finally:
                    log.flush()
                    os.fsync(log.fileno())
        return outcome


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, record: dict) -> None:
    _atomic_write(path, _encode(record))


def _now() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat()


def _check_workspace(workspace: Path, repository: Path) -> None:
    official_repo = Path(__file__).resolve().parents[1]
    for repo in (repository.resolve(), official_repo):
        if workspace.is_relative_to(repo) or repo.is_relative_to(workspace):
            raise ValidationError("MOCK workspace must be separate, outside repository (not an ancestor)")
    for relative in ("results", "state", "artifacts", "MOCK_MANIFEST.json", ".orchestrator.lock"):
        candidate = workspace / relative
        if candidate.is_symlink() or not candidate.resolve().is_relative_to(workspace):
            raise ValidationError("MOCK paths must not escape workspace via links")
    if workspace.exists():
        for candidate in workspace.rglob("*"):
            if candidate.is_symlink() or not candidate.resolve().is_relative_to(workspace):
                raise ValidationError("links are not allowed in MOCK workspace")


@contextlib.contextmanager
def _workspace_lock(workspace: Path):
    lock = workspace / ".orchestrator.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ConflictError("orchestrator active or stale lock requires manual inspection") from exc
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
            stream.flush()
            os.fsync(stream.fileno())
        yield
    finally:
        lock.unlink()


def validate_mock_artifacts(record: dict, workspace: Path) -> bool:
    """Mock-only resume hook; Phase 3 must supply real artifact provenance checks."""
    if record.get("artifact_kind") != "MOCK":
        return False
    for field in ("checkpoint_path", "protein_predictions_path", "log_path"):
        path = Path(record[field]).resolve()
        if not path.is_relative_to(workspace) or not path.is_file():
            return False
    return _hash(Path(record["checkpoint_path"]).read_bytes()) == record["checkpoint_hash"]


def _mock_profile(config: ExperimentConfig, source: dict, config_hash: str) -> dict:
    # Synthetic fixture values are explicitly isolated from scientific config.
    return {"artifact_kind": "MOCK", "configuration_hash": config_hash,
            "commit_sha": config.values["source_sha"], "repo_head": source["repo_head"],
            "train_hash": _hash(b"MOCK train")[:12], "patch_hash": _hash(b"MOCK patch")[:12],
            "split_fp": _hash(b"MOCK reference")[:12],
            "n_antigens": config.values["n_antigens"] or 3,
            "python_version": ".".join(map(str, sys.version_info[:3])),
            "torch_version": "MOCK-no-torch", "torch_geometric_version": "MOCK-no-pyg",
            "esm_version": "MOCK-no-esm", "runner_hash": _hash(Path(__file__).read_bytes()),
            "cpu_threads": 2, "ran_parallel": False}


def run_mock(config: ExperimentConfig, workspace: str | Path, *, behaviors: dict | None = None,
             max_runs: int | None = None, retry_void: bool | None = None,
             executor=execute_process, source_verifier=verify_source,
             resume_validator=validate_mock_artifacts) -> dict:
    """Sequential mock only. Stops on first failed attempt; retries require opt-in.

    max_runs is a session budget, never a change to the fixed 30-spec plan.
    Dependency injection exists for tests and future worker integration only.
    """
    specs = schedule(config)
    workspace = Path(workspace).resolve()
    repository = config.path("repository")
    _check_workspace(workspace, repository)
    if max_runs is not None and (type(max_runs) is not int or max_runs < 0):
        raise ValidationError("max_runs must be nonnegative integer or None")
    retry = config.values["retry_void"] if retry_void is None else retry_void
    if type(retry) is not bool:
        raise ValidationError("retry_void must be boolean")
    behaviors = dict(behaviors or {})
    if any(key not in {s.identity for s in specs} or val not in BEHAVIORS for key, val in behaviors.items()):
        raise ValidationError("invalid mock scenario mapping")
    source = source_verifier(repository, config.values["source_sha"])
    science_config = {k: v for k, v in config.values.items() if k not in ("retry_void", "timeout_sec")}
    config_hash = _hash(_encode({"config": science_config, "repository": str(repository)}))
    if workspace.exists() and any(workspace.iterdir()) and not (workspace / "MOCK_MANIFEST.json").is_file():
        raise ConflictError("existing nonempty workspace has no MOCK manifest")
    workspace.mkdir(parents=True, exist_ok=True)
    with _workspace_lock(workspace):
        manifest_path = workspace / "MOCK_MANIFEST.json"
        if manifest_path.exists():
            manifest = _loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("artifact_kind") != "MOCK" or manifest.get("configuration_hash") != config_hash:
                raise ConflictError("workspace configuration/provenance conflict")
            profile = manifest["profile"]
            if profile != _mock_profile(config, source, config_hash):
                raise ConflictError("MOCK profile, source HEAD or runner version changed")
        else:
            profile = _mock_profile(config, source, config_hash)
            _write(manifest_path, {"artifact_kind": "MOCK", "configuration_hash": config_hash,
                                   "profile": profile, "scientific_config": config.values,
                                   "unresolved": config.unresolved(), "source_verification": source})
        split_by_seed = {s: _hash(f"MOCK actual split {s}".encode())[:12] for s in range(15)}
        manager = ResultManager(workspace / "results", expected=profile,
                                expected_val_splits=split_by_seed)
        collector = repository / "results" / "collect.py"
        state_dir = workspace / "state"
        summary = {"artifact_kind": "MOCK", "workspace": str(workspace), "state": "partial",
                   "attempted": 0, "skipped": 0, "train_complete": 0, "failed": 0}

        def update(collection=None):
            progress = manager.scan()
            summary["completed"] = len(progress.completed)
            summary["pending"] = len(progress.pending)
            if collection is not None:
                summary["collection_state"] = collection.state
            _write(state_dir / "progress.json", {**summary, "updated_at": _now()})

        if manager.scan().has_errors:
            manager.collect(collector)  # revoke stale JSONL, never skip corrupt records
            raise ConflictError("invalid/conflicting records; preserve and repair before resume")
        for spec in specs:
            progress = manager.scan()
            key = (spec.branch, spec.seed)
            state_path = state_dir / f"{spec.identity}.json"
            if key in progress.completed:
                if not resume_validator(progress.completed[key], workspace):
                    raise ConflictError(f"resume artifact validation failed: {spec.identity}")
                summary["skipped"] += 1
                continue
            previous = _loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
            if previous is not None:
                if (not isinstance(previous, dict) or previous.get("artifact_kind") != "MOCK"
                        or previous.get("identity") != spec.identity
                        or previous.get("configuration_hash") != config_hash
                        or previous.get("phase") not in ("running", "train_complete", "success", "failed", "interrupted")
                        or not isinstance(previous.get("attempt_id"), str)
                        or not re.fullmatch(rf"MOCK_{spec.identity}_[0-9a-f]{{32}}", previous["attempt_id"])):
                    raise ConflictError(f"invalid state metadata: {spec.identity}")
            if previous and previous.get("phase") == "train_complete":
                # Not final success; no automatic eval policy selected in Phase 2.
                summary["train_complete"] += 1
                continue
            if previous and previous.get("phase") == "running":
                # Hard interruption recovery, with the prior attempt preserved.
                previous = {**previous, "phase": "interrupted", "reason": "stale running attempt", "ended_at": _now()}
                _write(state_path, previous)
                _write(workspace / "artifacts" / previous["attempt_id"] / "state.json", previous)
                manager.save_void(spec.branch, spec.seed, "MOCK stale interrupted attempt",
                                  metadata={"artifact_kind": "MOCK", "attempt_id": previous["attempt_id"]},
                                  replace_void=key in progress.voided)
                manager.collect(collector)
                progress = manager.scan()
            if key in progress.voided and not retry:
                summary["state"] = "retry_required"
                update(manager.collect(collector))
                return summary
            if max_runs is not None and summary["attempted"] >= max_runs:
                break
            attempt_id = f"MOCK_{spec.identity}_{uuid.uuid4().hex}"
            attempt_dir = workspace / "artifacts" / attempt_id
            attempt_dir.mkdir(parents=True)
            log_path = attempt_dir / "MOCK_worker.log"
            result_path = attempt_dir / "MOCK_result.json"
            template = {**profile, "seed": spec.seed, "branch": spec.branch,
                        "val_split_fp": split_by_seed[spec.seed], "n_params": spec.expected_n_params,
                        "status": "success", "auprc": 0.25, "duration_sec": 0.0,
                        "peak_ram_mib": 0.0, "peak_vram_mib": 0.0, "gpu_name": "MOCK-no-GPU",
                        "timestamp": _now(), "attempt_id": attempt_id,
                        "checkpoint_path": str(attempt_dir / "MOCK_checkpoint.txt"),
                        "checkpoint_hash": _hash(b"MOCK checkpoint, not model weights\n"),
                        "protein_predictions_path": str(attempt_dir / "MOCK_predictions.json"),
                        "log_path": str(log_path)}
            request_path = attempt_dir / "MOCK_request.json"
            _write(request_path, {"artifact_kind": "MOCK", "behavior": behaviors.get(spec.identity, "success"),
                                  "record": template, "output": str(result_path)})
            environment = {**os.environ, **config.values["environment"],
                           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
                           "CUDA_VISIBLE_DEVICES": ""}
            worker_argv = [sys.executable, "-B", "-u", str(Path(__file__).with_name("mock_worker.py")), str(request_path)]
            state = {"artifact_kind": "MOCK", "identity": spec.identity, "attempt_id": attempt_id,
                     "configuration_hash": config_hash,
                     "phase": "running", "started_at": _now(), "planned_argv": planned_argv(spec),
                     "worker_argv": worker_argv}
            _write(state_path, state)
            _write(attempt_dir / "state.json", state)
            summary["attempted"] += 1
            try:
                outcome = executor(worker_argv, environment=environment, cwd=attempt_dir,
                                   log_path=log_path, timeout=config.values["timeout_sec"])
            except KeyboardInterrupt:
                outcome = ProcessOutcome("interrupted", None, "parent interrupted")
            except OSError as exc:
                outcome = ProcessOutcome("launch_error", None, str(exc))
            reason = None
            phase = "success"
            if outcome.state != "exited" or outcome.returncode != 0:
                reason = f"MOCK {outcome.state}, exit={outcome.returncode}: {outcome.detail}"
                phase = "interrupted" if outcome.state == "interrupted" else "failed"
            else:
                try:
                    payload = _loads(result_path.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict) or payload.get("artifact_kind") != "MOCK":
                        raise ValidationError("payload must be explicitly MOCK")
                    if payload.get("phase") == "train_complete":
                        if payload.get("attempt_id") != attempt_id or payload.get("identity") != spec.identity:
                            raise ValidationError("train_complete identity mismatch")
                        phase = "train_complete"
                    else:
                        if payload.get("status") != "success":
                            raise ValidationError("exit 0 requires a success or train_complete payload")
                        validate_run(payload, filename=f"{spec.identity}.json",
                                     expected={**profile, "val_split_fp": split_by_seed[spec.seed],
                                               "attempt_id": attempt_id})
                        if not resume_validator(payload, workspace):
                            raise ValidationError("MOCK artifacts missing or invalid")
                        manager.save_success(payload, replace_void=retry)
                except (OSError, ValueError, TypeError) as exc:
                    reason, phase = f"MOCK invalid/missing result: {exc}", "failed"
            state = {**state, "phase": phase, "ended_at": _now(), "returncode": outcome.returncode,
                     "reason": reason}
            _write(attempt_dir / "state.json", state)
            _write(state_path, state)
            if reason is not None:
                summary["failed"] += 1
                manager.save_void(spec.branch, spec.seed, reason,
                                  metadata={"artifact_kind": "MOCK", "attempt_id": attempt_id,
                                            "log_path": str(log_path)}, replace_void=retry)
                summary["state"] = phase
            elif phase == "train_complete":
                summary["train_complete"] += 1
            collection = manager.collect(collector)
            update(collection)
            if collection.state in ("data_error", "collector_error"):
                summary["state"] = collection.state
                update()
                return summary
            if reason is not None:
                return summary
        collection = manager.collect(collector)
        summary["state"] = "complete" if manager.scan().complete else "partial"
        if collection.state in ("data_error", "collector_error"):
            summary["state"] = collection.state
        update(collection)
        return summary


def launch_fixture_worker(request: dict, fixture_file: Path, *, executor=execute_process, monitor_factory=None) -> dict:
    """Phase 3 subprocess contract; shares Phase 2 cleanup/env, never stores success.

    fixture_file is explicitly supplied test code inside the temporary workspace.
    There is no automatic mapping from a completion payload to ResultManager.
    """
    from .worker import GUARDS, validate_request
    from .artifact_validator import safe_path
    config = validate_request(request)
    workspace = Path(request["workspace"]).resolve()
    _check_workspace(workspace, Path(__file__).resolve().parents[1] if request.get("fixture_layout") == "embedded"
                     else config.path("repository"))
    fixture_file = safe_path(workspace, fixture_file)
    attempt_dir = safe_path(workspace, Path(request["attempt_id"]) / "request.json",
                            must_exist=False).parent
    attempt_dir.mkdir(parents=True, exist_ok=False)
    output = attempt_dir / "completion.json"
    request = {**request, "output": str(output)}
    request_path = attempt_dir / "request.json"
    _write(request_path, request)
    environment = {**os.environ, **config.values["environment"], "CUDA_VISIBLE_DEVICES": "",
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    monitor = None
    resource_path = attempt_dir / "train_resources.json"
    if monitor_factory is not None:
        identity = {k: request[k] for k in ("branch", "seed", "attempt_id", "configuration_hash")}
        monitor = monitor_factory({**identity, "phase": "train"}, resource_path)
    outcome = executor([sys.executable, "-B", "-m", "experiments.worker", str(request_path),
                        "--fixture-file", str(fixture_file)], environment=environment,
                       cwd=Path(__file__).resolve().parents[1],
                       log_path=attempt_dir / "worker.log", timeout=config.values["timeout_sec"],
                       **({"monitor": monitor} if monitor is not None else {}))
    payload = _loads(output.read_text(encoding="utf-8")) if output.is_file() else None
    if payload is not None:
        for key in ("kind", "attempt_id", "branch", "seed", "configuration_hash"):
            if payload.get(key) != request[key]:
                raise ValidationError(f"worker completion identity mismatch: {key}")
        if payload.get("phase") not in ("failed", "train_complete") or "auprc" in payload:
            raise ValidationError("Phase 3 completion cannot be canonical success")
        if payload["phase"] == "train_complete" and (
                outcome.state != "exited" or outcome.returncode != 0 or
                set(payload.get("guards", {})) != set(GUARDS) or
                any(row.get("status") != "PASS" for row in payload["guards"].values())):
            raise ValidationError("train_complete without successful process and seven guards")
    return {"outcome": asdict(outcome), "completion": payload, "canonical_success": False,
            "evidence_path": str(output), "log_path": str(attempt_dir / "worker.log"),
            "resource_evidence_path": str(resource_path) if monitor is not None else None}


def record_fixture_completion(manager: ResultManager, request: dict, result: dict, *, retry_void=False):
    """Persist only void through the existing manager; train_complete remains pending.

    Caller retains completion.json and may use manager.collect() as in Phase 2.
    No metrics/resources are synthesized and no success transition exists in Phase 3.
    """
    from .worker import GUARDS, validate_request
    from .artifact_validator import safe_path
    validate_request(request)
    workspace = Path(request["workspace"]).resolve()
    _check_workspace(workspace, Path(__file__).resolve().parents[1])
    if not manager.root.resolve().is_relative_to(workspace):
        raise ValidationError("fixture results must remain inside temporary workspace")
    payload = result.get("completion")
    if payload is not None:
        evidence_path = safe_path(workspace, result["evidence_path"])
        if _loads(evidence_path.read_text(encoding="utf-8")) != payload:
            raise ValidationError("completion differs from persisted evidence")
        for key in ("kind", "attempt_id", "branch", "seed", "configuration_hash"):
            if payload.get(key) != request[key]:
                raise ValidationError("completion identity mismatch")
        if payload.get("phase") == "train_complete":
            if (result["outcome"]["state"] != "exited" or result["outcome"]["returncode"] != 0 or
                    set(payload.get("guards", {})) != set(GUARDS) or
                    any(g.get("status") != "PASS" for g in payload["guards"].values())):
                raise ValidationError("train_complete evidence incomplete")
            return "train_complete"
        if payload.get("phase") != "failed":
            raise ValidationError("worker cannot publish canonical success")
    reason = payload.get("failure_reason", "worker failed") if payload else str(result["outcome"])
    manager.save_void(request["branch"], request["seed"], reason,
        metadata={"artifact_kind": "MOCK_PHASE3", "attempt_id": request["attempt_id"],
                  "evidence_path": result["evidence_path"], "log_path": result["log_path"]},
        replace_void=retry_void)
    return "void"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("dry-run", "mock", "real"), default="dry-run")
    parser.add_argument("--mock-workspace")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--retry-void", action="store_true", default=None)
    parser.add_argument("--mock-behavior", choices=BEHAVIORS, default="success")
    parser.add_argument("--mock-run", default="base_seed00")
    args = parser.parse_args(argv)
    try:
        if args.mode == "real":
            raise RealExecutionLocked("REAL MODE LOCKED: Phase 4/5 acceptance, runtime verification and approvals required.")
        config = load_config(args.config)
        if args.mode == "dry-run":
            output = dry_run(config)
        else:
            workspace = args.mock_workspace or tempfile.mkdtemp(prefix="RoBep-MOCK-")
            output = run_mock(config, workspace, max_runs=args.max_runs, retry_void=args.retry_void,
                              behaviors={args.mock_run: args.mock_behavior})
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if output.get("state", "partial") in ("partial", "complete") else 1
    except (ValidationError, RealExecutionLocked, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
