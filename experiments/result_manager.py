"""Strict result storage and legacy collector adapter (standard library only)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import Any, Mapping


LEGACY_FIELDS = (
    "commit_sha", "seed", "branch", "auprc", "split_fp", "train_hash",
    "patch_hash", "n_params", "python_version", "n_antigens", "duration_sec",
    "ran_parallel", "gpu_name", "timestamp",
)
EXTRA_FIELDS = (
    "status", "val_split_fp", "peak_ram_mib", "peak_vram_mib", "cpu_threads",
    "torch_version", "torch_geometric_version", "esm_version", "checkpoint_path",
    "checkpoint_hash", "protein_predictions_path", "log_path", "repo_head",
    "runner_hash",
)
INVARIANTS = (
    "commit_sha", "split_fp", "train_hash", "patch_hash", "python_version",
    "n_antigens",
)
PARAM_COUNTS = {"base": 4_758_039, "bigru": 5_725_239}
EXPECTED_KEYS = frozenset((b, s) for b in PARAM_COUNTS for s in range(15))
HASH_LENGTHS = {
    "commit_sha": 40, "repo_head": 40, "split_fp": 12, "val_split_fp": 12,
    "train_hash": 12, "patch_hash": 12, "checkpoint_hash": 64, "runner_hash": 64,
}
Key = tuple[str, int]


class ValidationError(ValueError):
    """Record or collection is invalid."""


class ConflictError(ValidationError):
    """Existing evidence cannot be overwritten implicitly."""


def _key(branch: Any, seed: Any) -> Key:
    if type(seed) is not int or not 0 <= seed <= 14:
        raise ValidationError("seed must be an integer in 0..14 (not bool)")
    if not isinstance(branch, str) or branch not in PARAM_COUNTS:
        raise ValidationError("branch must be base or bigru")
    return branch, seed


def run_filename(branch: str, seed: int) -> str:
    branch, seed = _key(branch, seed)
    return f"{branch}_seed{seed:02d}.json"


def _filename_key(name: str) -> Key:
    match = re.fullmatch(r"(base|bigru)_seed(\d{2})\.json", name)
    if not match:
        raise ValidationError(f"invalid filename: {name}")
    return _key(match[1], int(match[2]))


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a nonempty string")


def _number(value: Any, name: str, maximum: float | None = None) -> None:
    if type(value) not in (int, float):
        raise ValidationError(f"{name} must be a number (not bool)")
    try:
        valid = math.isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid or (maximum is not None and value > maximum):
        raise ValidationError(f"{name} must be finite, nonnegative"
                              + (f" and <= {maximum}" if maximum is not None else ""))


def _reject_constant(value: str) -> None:
    raise ValidationError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_unique_object)


def _encode(record: Mapping[str, Any]) -> bytes:
    try:
        return (json.dumps(record, ensure_ascii=False, sort_keys=True,
                           indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"not finite JSON data: {exc}") from exc


def validate_run(record: Any, *, filename: str | None = None,
                 expected: Mapping[str, Any] | None = None) -> dict:
    """Validate a success or void record, returning a detached JSON copy.

    expected values are supplied by the caller; matching them is not proof
    of artifact contents or of the historical patch_hash algorithm.
    """
    if not isinstance(record, dict):
        raise ValidationError("record must be a JSON object")
    if any(not isinstance(k, str) for k in record):
        raise ValidationError("record keys must be strings")
    record = _loads(_encode(record).decode("utf-8"))
    file_key = _filename_key(filename) if filename is not None else None
    if record.get("status") == "void":
        _text(record.get("void_reason"), "void_reason")
        if "auprc" in record:
            raise ValidationError("void records must not contain auprc")
        if "branch" in record or "seed" in record:
            identity = _key(record.get("branch"), record.get("seed"))
            if file_key is not None and file_key != identity:
                raise ValidationError("filename does not match void metadata")
        # Minimal legacy void has identity in its filename, supplied by storage.
        return record

    missing = set(LEGACY_FIELDS + EXTRA_FIELDS) - record.keys()
    if missing:
        raise ValidationError(f"missing fields: {sorted(missing)}")
    if record["status"] != "success":
        raise ValidationError("status must be success or void")
    identity = _key(record["branch"], record["seed"])
    if file_key is not None and identity != file_key:
        raise ValidationError("filename does not match record")
    _number(record["auprc"], "auprc", 1)
    _number(record["duration_sec"], "duration_sec")
    for name in ("peak_ram_mib", "peak_vram_mib"):
        _number(record[name], name)
    for name in ("n_antigens", "n_params", "cpu_threads"):
        if type(record[name]) is not int or record[name] <= 0:
            raise ValidationError(f"{name} must be a positive integer")
    if record["n_params"] != PARAM_COUNTS[record["branch"]]:
        raise ValidationError("n_params does not match branch")
    if record["cpu_threads"] != 2:
        raise ValidationError("cpu_threads must be 2")
    if type(record["ran_parallel"]) is not bool:
        raise ValidationError("ran_parallel must be boolean")
    for name, length in HASH_LENGTHS.items():
        if not isinstance(record[name], str) or not re.fullmatch(
                rf"[0-9a-f]{{{length}}}", record[name]):
            raise ValidationError(f"{name} must be {length} lowercase hex characters")
    for name in ("python_version", "torch_version", "torch_geometric_version",
                 "esm_version", "gpu_name", "checkpoint_path",
                 "protein_predictions_path", "log_path", "timestamp"):
        _text(record[name], name)
    if not re.fullmatch(r"\d+\.\d+\.\d+", record["python_version"]):
        raise ValidationError("python_version must be major.minor.patch")
    try:
        stamp = record["timestamp"]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
                            r"(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})", stamp):
            raise ValueError("ISO8601 timestamp with timezone required")
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            raise ValueError("timezone required")
    except ValueError as exc:
        raise ValidationError(f"invalid timestamp: {exc}") from exc
    for name, value in (expected or {}).items():
        if name not in record or type(record[name]) is not type(value) or record[name] != value:
            raise ValidationError(f"manifest mismatch: {name}")
    return record


def _sync_directory(directory: Path) -> None:
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                     dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@dataclass
class Progress:
    completed: dict[Key, dict] = field(default_factory=dict)
    voided: dict[Key, dict] = field(default_factory=dict)
    invalid_files: dict[str, str] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)

    @property
    def pending(self) -> list[Key]:
        return sorted(EXPECTED_KEYS - self.completed.keys())

    @property
    def complete(self) -> bool:
        return (set(self.completed) == EXPECTED_KEYS and not self.voided
                and not self.invalid_files and not self.conflicts)

    @property
    def has_errors(self) -> bool:
        return bool(self.invalid_files or self.conflicts)


@dataclass(frozen=True)
class CollectionResult:
    state: str  # incomplete (empty), partial, data_error, collector_error, complete
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    report_path: Path | None = None
    snapshot_path: Path | None = None


class ResultManager:
    """Manage one experiment directory. All cooperative writers use one lock.

    expected contains shared values from an approved external manifest.
    expected_val_splits optionally maps each seed to its actual validation FP.
    No external artifacts are opened or asserted to exist by this Phase 1 API.
    """

    def __init__(self, results_dir: str | Path, *, expected: Mapping | None = None,
                 expected_val_splits: Mapping[int, str] | None = None):
        self.root = Path(results_dir)
        self.runs_dir = self.root / "runs"
        self.expected = dict(expected or {})
        self.expected_val_splits = dict(expected_val_splits or {})
        for seed, value in self.expected_val_splits.items():
            _key("base", seed)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{12}", value):
                raise ValidationError("invalid expected validation fingerprint")

    def _validate(self, record: Any, filename: str) -> dict:
        result = validate_run(record, filename=filename, expected=self.expected)
        if result.get("status") == "success":
            expected_fp = self.expected_val_splits.get(result["seed"])
            if expected_fp is not None and result["val_split_fp"] != expected_fp:
                raise ValidationError("actual validation fingerprint differs from manifest")
        return result

    @contextlib.contextmanager
    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / ".result_manager.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise ConflictError("manager locked; inspect stale lock before manual recovery") from exc
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(str(os.getpid()))
                stream.flush()
                os.fsync(stream.fileno())
            yield
        finally:
            lock.unlink()

    def scan(self) -> Progress:
        """Only consistent, uniquely named valid successes are resumable."""
        progress = Progress()
        identities: dict[Key, list[str]] = {}
        if not self.runs_dir.exists():
            return progress
        for path in sorted(self.runs_dir.glob("*.json")):
            try:
                record = _loads(path.read_text(encoding="utf-8"))
                identity = None
                if isinstance(record, dict) and ("seed" in record or "branch" in record):
                    identity = _key(record.get("branch"), record.get("seed"))
                else:
                    identity = _filename_key(path.name)
                identities.setdefault(identity, []).append(path.name)
                record = self._validate(record, path.name)
                target = progress.voided if record["status"] == "void" else progress.completed
                target[identity] = record
            except (OSError, ValueError, TypeError) as exc:
                progress.invalid_files[path.name] = str(exc)
        blocked = set()
        for identity, names in identities.items():
            if len(names) > 1:
                progress.conflicts.append(f"duplicate {identity}: {names}")
                blocked.add(identity)
        for name in INVARIANTS:
            values = {r[name] for r in progress.completed.values()}
            if len(values) > 1:
                progress.conflicts.append(f"invariant conflict: {name}")
                blocked.update(progress.completed)
        for seed in range(15):
            base = progress.completed.get(("base", seed))
            bigru = progress.completed.get(("bigru", seed))
            if base and bigru and base["val_split_fp"] != bigru["val_split_fp"]:
                progress.conflicts.append(f"val_split_fp conflict: seed {seed}")
                blocked.update((("base", seed), ("bigru", seed)))
        for identity in blocked:
            progress.completed.pop(identity, None)
        return progress

    def _archive(self, path: Path) -> Path:
        archive = self.root / "history" / f"{path.name}.{uuid.uuid4().hex}.archive"
        _atomic_write(archive, path.read_bytes())
        return archive

    def save_success(self, record: dict, *, replace_void: bool = False) -> Path:
        if not isinstance(record, dict):
            raise ValidationError("record must be a JSON object")
        name = run_filename(record.get("branch"), record.get("seed"))
        result = self._validate(record, name)
        if result["status"] != "success":
            raise ValidationError("save_success requires status=success")
        return self._save(result, name, replace_void=replace_void)

    def save_void(self, branch: str, seed: int, reason: str, *,
                  metadata: Mapping | None = None, replace_void: bool = False) -> Path:
        name = run_filename(branch, seed)
        extra = dict(metadata or {})
        if set(extra) & {"status", "void_reason", "branch", "seed", "auprc"}:
            raise ValidationError("void metadata cannot override reserved fields")
        record = {**extra, "status": "void", "void_reason": reason,
                  "branch": branch, "seed": seed}
        return self._save(self._validate(record, name), name, replace_void=replace_void)

    def _save(self, record: dict, name: str, *, replace_void: bool) -> Path:
        path = self.runs_dir / name
        with self._lock():
            if path.exists():
                try:
                    old = self._validate(_loads(path.read_text(encoding="utf-8")), name)
                except (ValueError, OSError) as exc:
                    raise ConflictError("existing file invalid; preserve and investigate") from exc
                if old == record:
                    return path  # idempotent, no extra artifact
                if old["status"] != "void" or not replace_void:
                    raise ConflictError(f"refusing to overwrite {path}")
                self._archive(path)  # durable evidence BEFORE replacement
            self._revoke_report()
            _atomic_write(path, _encode(record))
        return path

    def _revoke_report(self) -> None:
        output = self.root / "runs.jsonl"
        if output.exists():
            self._archive(output)
            output.unlink()
            _sync_directory(self.root)

    def collect(self, collector_path: str | Path, *, timeout: float = 60) -> CollectionResult:
        """Run an unchanged collector copy on isolated validated records.

        Valid partial snapshots are published after each run. Official access must use
        require_report(), which rechecks current records and JSONL contents.
        """
        with self._lock():
            self._revoke_report()
            progress = self.scan()
            if progress.has_errors:
                return CollectionResult("data_error", None)
            if not progress.completed:
                output = self.root / "runs.jsonl"
                _atomic_write(output, b"")
                return CollectionResult("incomplete", None, snapshot_path=output)
            with tempfile.TemporaryDirectory(prefix="robep-collect-") as temporary:
                stage = Path(temporary)
                staged_runs = stage / "runs"
                staged_runs.mkdir()
                for (branch, seed), record in progress.completed.items():
                    (staged_runs / run_filename(branch, seed)).write_bytes(_encode(record))
                try:
                    shutil.copyfile(collector_path, stage / "collect.py")
                    child = subprocess.run(
                        [sys.executable, "-B", str(stage / "collect.py")],
                        cwd=stage, capture_output=True, text=True, encoding="utf-8",
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=timeout,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    return CollectionResult("collector_error", None, stderr=str(exc))
                incomplete_pair = any(
                    (("base", s) in progress.completed) != (("bigru", s) in progress.completed)
                    for s in range(15))
                acceptable = child.returncode == 0 or (child.returncode == 1 and incomplete_pair)
                try:
                    raw = (stage / "runs.jsonl").read_bytes()
                    records = [_loads(line) for line in raw.decode("utf-8").splitlines()]
                    ordered = [progress.completed[k] for k in sorted(progress.completed)]
                    if records != ordered:
                        raise ValidationError("collector output differs from validated snapshot")
                except (OSError, ValueError) as exc:
                    return CollectionResult("collector_error", child.returncode,
                                            child.stdout, child.stderr + str(exc))
                if not acceptable:
                    return CollectionResult("collector_error", child.returncode,
                                            child.stdout, child.stderr)
                # Snapshot check also catches non-cooperative edits during subprocess.
                current = self.scan()
                if (current.has_errors or current.completed != progress.completed
                        or current.voided != progress.voided):
                    return CollectionResult("data_error", child.returncode,
                                            child.stdout, "records changed during collection")
                output = self.root / "runs.jsonl"
                _atomic_write(output, raw)
                if not progress.complete:
                    return CollectionResult("partial", child.returncode, child.stdout,
                                            child.stderr, snapshot_path=output)
                return CollectionResult("complete", child.returncode,
                                        child.stdout, child.stderr, output, output)

    def require_report(self) -> Path:
        """Reject incomplete, stale or modified JSONL before official use."""
        with self._lock():
            progress = self.scan()
            if not progress.complete:
                raise ValidationError("official report requires exactly 30 consistent successes")
            output = self.root / "runs.jsonl"
            try:
                records = [_loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            except (OSError, ValueError) as exc:
                raise ValidationError("missing or malformed report") from exc
            if records != [progress.completed[k] for k in sorted(progress.completed)]:
                raise ValidationError("report is stale or differs from source records")
            return output
