"""Validated Phase 2 configuration; no scientific defaults for unresolved data."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re

from .result_manager import PARAM_COUNTS, ValidationError, _encode, _loads

PINNED_SHA = "b1e9676d98b7ce444eb992422120941fd0194edd"
ENVIRONMENT = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
FIELDS = {
    "source_sha", "seeds", "branches", "radius", "k", "device_id", "execution_policy",
    "environment", "expected_cpu_threads", "expected_n_params", "n_antigens",
    "train_hash", "patch_hash", "split_fp", "val_split_fp_by_seed", "cache_hash",
    "versions", "paths", "timeout_sec", "retry_void", "evaluation_policy",
}

MONITOR_PROPOSAL = {"interval_sec": 1.0, "resource_policy": None, "duration_policy": None,
                    "gpu_uuid": None, "required": ["ram", "vram", "duration"]}


def monitor_config(value=None):
    value = MONITOR_PROPOSAL if value is None else value
    _exact_fields(value, MONITOR_PROPOSAL, "monitor")
    value = _loads(_encode(value).decode("utf-8"))
    interval = value["interval_sec"]
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValidationError("monitor interval must be finite and positive")
    if value["required"] != ["ram", "vram", "duration"]:
        raise ValidationError("RAM/VRAM/duration evidence are all required")
    for field in ("resource_policy", "duration_policy"):
        if value[field] not in (None, "proposal", "approved-fixture", "approved-production"):
            raise ValidationError("unknown resource policy declaration; approval evidence is checked separately")
    _nullable_text(value["gpu_uuid"], "gpu_uuid")
    if value["gpu_uuid"] is not None and not value["gpu_uuid"].startswith("GPU-"):
        raise ValidationError("full GPU UUID required; MIG mapping is not implemented")
    return value


def _exact_fields(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValidationError(f"{label}: expected exactly {sorted(fields)}")


def _nullable_text(value, label):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValidationError(f"{label}: expected nonempty string or null")


@dataclass(frozen=True)
class ExperimentConfig:
    values: dict
    base_dir: Path

    @classmethod
    def from_mapping(cls, mapping: dict, base_dir: str | Path = ".") -> "ExperimentConfig":
        if not isinstance(mapping, dict):
            raise ValidationError("configuration must be object")
        _exact_fields({k: v for k, v in mapping.items() if k != "monitor"}, FIELDS, "configuration")
        monitor_config(mapping.get("monitor"))
        data = _loads(_encode(mapping).decode("utf-8"))
        fixed = {"source_sha": PINNED_SHA, "branches": ["base", "bigru"],
                 "radius": 18, "k": 7, "execution_policy": "sequential",
                 "expected_cpu_threads": 2, "environment": ENVIRONMENT,
                 "expected_n_params": PARAM_COUNTS}
        for key, value in fixed.items():
            if type(data[key]) is not type(value) or data[key] != value:
                raise ValidationError(f"{key} differs from frozen plan")
        if data["seeds"] != list(range(15)) or any(type(s) is not int for s in data["seeds"]):
            raise ValidationError("seeds must be exactly integers 0..14 in order")
        if any(type(v) is not int for v in data["expected_n_params"].values()):
            raise ValidationError("expected_n_params must contain integers")
        if type(data["device_id"]) is not int or data["device_id"] < 0:
            raise ValidationError("device_id must be a nonnegative integer")
        n = data["n_antigens"]
        if n is not None and (type(n) is not int or n <= 0):
            raise ValidationError("n_antigens must be a positive integer or null")
        for key, size in (("train_hash", 12), ("patch_hash", 12), ("split_fp", 12), ("cache_hash", 64)):
            value = data[key]
            if value is not None and (not isinstance(value, str) or
                                      not re.fullmatch(rf"[0-9a-f]{{{size}}}", value)):
                raise ValidationError(f"{key}: expected {size} lowercase hex or null")
        splits = data["val_split_fp_by_seed"]
        if splits is not None:
            if not isinstance(splits, dict):
                raise ValidationError("val_split_fp_by_seed must be object or null")
            for key, value in splits.items():
                if key not in {str(i) for i in range(15)}:
                    raise ValidationError("unknown seed in val_split_fp_by_seed")
                if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{12}", value)):
                    raise ValidationError("invalid actual fingerprint")
        _exact_fields(data["versions"], ("python", "torch", "torch_geometric", "esm"), "versions")
        for key, value in data["versions"].items():
            _nullable_text(value, key)
        py = data["versions"]["python"]
        if py is not None and not re.fullmatch(r"\d+\.\d+\.\d+", py):
            raise ValidationError("python version must be major.minor.patch")
        _exact_fields(data["paths"], ("repository", "data", "cache", "results", "state", "artifacts"), "paths")
        for key, value in data["paths"].items():
            _nullable_text(value, key)
        if data["paths"]["repository"] is None:
            raise ValidationError("repository path is required")
        timeout = data["timeout_sec"]
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError("timeout_sec must be finite and positive")
        if type(data["retry_void"]) is not bool:
            raise ValidationError("retry_void must be boolean")
        if data["evaluation_policy"] not in (None, "deferred", "per_run"):
            raise ValidationError("evaluation_policy must be null, deferred or per_run")
        return cls(data, Path(base_dir).resolve())

    def path(self, key: str) -> Path | None:
        value = self.values["paths"][key]
        if value is None:
            return None
        return (self.base_dir / value).resolve()

    def unresolved(self) -> list[str]:
        missing = [key for key in ("n_antigens", "train_hash", "patch_hash", "split_fp",
                                   "cache_hash", "evaluation_policy") if self.values[key] is None]
        for group in ("versions", "paths"):
            missing.extend(f"{group}.{key}" for key, value in self.values[group].items() if value is None)
        splits = self.values["val_split_fp_by_seed"] or {}
        missing.extend(f"val_split_fp_by_seed.{i}" for i in range(15) if splits.get(str(i)) is None)
        monitor = monitor_config(self.values.get("monitor"))
        missing.extend(f"monitor.{k}" for k in ("resource_policy", "duration_policy", "gpu_uuid")
                       if monitor[k] in (None, "proposal"))
        return missing


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).resolve()
    return ExperimentConfig.from_mapping(_loads(path.read_text(encoding="utf-8")), path.parent)
