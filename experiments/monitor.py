"""Sampled process-tree RSS and per-PID NVML VRAM. No torch/bce imports.

The executor polls this object while the child runs; no monitor thread is created.
Backends are lazy and injectable. Unavailable measurements are None, never zero.
"""
from datetime import datetime, timezone
import math
import re
from pathlib import Path
import time
from uuid import UUID

from .preflight import require
from .result_manager import _atomic_write, _encode

MIB = 2 ** 20
METHOD = "sampled-process-tree-rss+nvml-per-pid-v1"
DURATION_POLICY = "train-plus-final-eval-processes-excluding-gap-v1"


def normalize_gpu_uuid(value):
    """Canonical full physical GPU UUID; never accept MIG, prefixes or ordinals."""
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError:
            require(False, "invalid GPU UUID encoding")
    if isinstance(value, UUID):
        value = str(value)
    require(isinstance(value, str) and re.fullmatch(
        r"(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", value),
        "invalid/missing physical GPU UUID; MIG unsupported")
    return "GPU-" + value.removeprefix("GPU-").lower()


def match_cuda_uuids(cuda_uuids, nvml_uuids):
    """Normalize API identities and verify membership, preserving CUDA logical order."""
    require(isinstance(cuda_uuids, (list, tuple)) and bool(cuda_uuids), "CUDA UUID inventory empty/missing")
    require(isinstance(nvml_uuids, (list, tuple)) and bool(nvml_uuids), "NVML UUID inventory empty/missing")
    cuda = [normalize_gpu_uuid(value) for value in cuda_uuids]
    nvml = [normalize_gpu_uuid(value) for value in nvml_uuids]
    require(len(set(cuda)) == len(cuda), "duplicate CUDA UUID")
    require(len(set(nvml)) == len(nvml), "duplicate NVML UUID")
    require(set(cuda) <= set(nvml), "CUDA/NVML UUID mismatch")
    return cuda, nvml


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def make_monitor(config, identity, output_path, environment, *, cuda_ordinal_uuids=None):
    """Lazy production-backend wiring only; does not authorize or start a worker.

    Runtime observations are MEASURED, never relabeled as fixture data. Phase 4
    fixture finalization deliberately cannot publish these as real success.
    """
    from .config import monitor_config
    policy = monitor_config(config.values.get("monitor"))
    return ResourceMonitor(identity, interval_sec=policy["interval_sec"], output_path=output_path,
        gpu_factory=lambda: NvmlBackend(logical_id=config.values["device_id"],
            visible_devices=environment.get("CUDA_VISIBLE_DEVICES"), expected_uuid=policy["gpu_uuid"],
            cuda_ordinal_uuids=cuda_ordinal_uuids))


class PsutilBackend:
    def __init__(self, api=None):
        if api is None:
            import psutil as api
        self.api = api
        self.known = {}

    def bind(self, pid):
        self.root = pid
        self.known[pid] = self.api.Process(pid).create_time()

    def same_process(self, pid, created):
        try:
            # Fresh object: do not trust cached Process.create_time across PID reuse.
            return self.api.Process(pid).create_time() == created
        except self.api.NoSuchProcess:
            return False

    def sample(self):
        errors, notices, candidates = [], [], dict(self.known)
        for pid, created in list(self.known.items()):
            try:
                process = self.api.Process(pid)
                if process.create_time() != created:
                    errors.append(f"PID reuse: {pid}")
                    continue
                for child in process.children(recursive=True):
                    birth = child.create_time()
                    if child.pid in self.known and self.known[child.pid] != birth:
                        errors.append(f"descendant PID reuse: {child.pid}")
                        continue
                    candidates[child.pid] = birth
            except self.api.NoSuchProcess:
                notices.append(f"process exited: {pid}")
            except self.api.AccessDenied:
                errors.append(f"AccessDenied enumerating PID {pid}")
        self.known.update(candidates)  # retain tracked descendants even if reparented
        rss, identities = {}, {}
        for pid, created in candidates.items():
            try:
                process = self.api.Process(pid)
                if process.create_time() != created:
                    errors.append(f"PID reuse: {pid}")
                    continue
                value = process.memory_info().rss
                require(type(value) is int and value >= 0, "invalid RSS")
                if not self.same_process(pid, created):
                    notices.append(f"process exited during sample: {pid}")
                    continue
                rss[pid], identities[pid] = value, created
            except self.api.NoSuchProcess:
                notices.append(f"process exited: {pid}")
            except self.api.AccessDenied:
                errors.append(f"AccessDenied reading PID {pid}")
        return {"rss_bytes": sum(rss.values()) if rss and not errors else None,
                "processes": identities, "rss_by_pid": rss,
                "errors": sorted(set(errors)), "notices": sorted(set(notices))}


def resolve_gpu(logical_id, visible_devices, inventory, *, cuda_ordinal_uuids=None):
    """Never assume CUDA ordinals equal NVML indices. Ordinal table must be verified.

    inventory contains NVML UUID/name/index entries. Integer visibility or unset
    visibility requires a separately verified CUDA ordinal->UUID table (no torch here).
    UUID visibility works directly. MIG/MPS require separate acceptance and are unsupported.
    """
    require(type(logical_id) is int and logical_id >= 0, "invalid logical device")
    uuids = [d["uuid"] for d in inventory]
    require(len(set(uuids)) == len(uuids), "ambiguous GPU inventory")
    if cuda_ordinal_uuids is not None:
        cuda_ordinal_uuids, normalized = match_cuda_uuids(cuda_ordinal_uuids, uuids)
        inventory = [dict(device, uuid=value) for device, value in zip(inventory, normalized)]
        uuids = normalized
    if visible_devices is None:
        require(cuda_ordinal_uuids is not None, "CUDA ordinal mapping unresolved")
        visible = list(cuda_ordinal_uuids)
    else:
        require(bool(visible_devices.strip()), "CUDA devices hidden")
        tokens = [token.strip() for token in visible_devices.split(",")]
        visible = []
        for token in tokens:
            if token.isdecimal():
                require(cuda_ordinal_uuids is not None and int(token) < len(cuda_ordinal_uuids),
                        "numeric CUDA ordinal mapping unresolved")
                visible.append(cuda_ordinal_uuids[int(token)])
            else:
                require(token.startswith("GPU-"), "unsupported CUDA visibility/MIG identifier")
                matches = [uuid for uuid in uuids if uuid.startswith(token)]
                require(len(matches) == 1, "ambiguous/unknown UUID")
                visible.append(matches[0])
    require(len(set(visible)) == len(visible) and set(visible) <= set(uuids), "invalid GPU mapping")
    require(logical_id < len(visible), "logical device outside visibility")
    return next(d for d in inventory if d["uuid"] == visible[logical_id])


class NvmlBackend:
    def __init__(self, *, logical_id, visible_devices, expected_uuid, cuda_ordinal_uuids=None, api=None):
        self.api, self.initialized = api, False
        self.options = (logical_id, visible_devices, expected_uuid, cuda_ordinal_uuids)

    def open(self):
        if self.api is None:
            import pynvml
            self.api = pynvml
        api = self.api
        api.nvmlInit()
        self.initialized = True
        inventory = []
        def decode(value): return value.decode() if isinstance(value, bytes) else value
        for index in range(api.nvmlDeviceGetCount()):
            handle = api.nvmlDeviceGetHandleByIndex(index)
            inventory.append({"index": index, "uuid": decode(api.nvmlDeviceGetUUID(handle)),
                              "name": decode(api.nvmlDeviceGetName(handle))})
        logical, visible, expected, ordinals = self.options
        self.identity = resolve_gpu(logical, visible, inventory, cuda_ordinal_uuids=ordinals)
        require(expected is not None and self.identity["uuid"] == expected, "GPU UUID policy mismatch")
        self.handle = api.nvmlDeviceGetHandleByIndex(self.identity["index"])
        # Reject MIG where aggregate/per-instance attribution requires a separate policy.
        if hasattr(api, "nvmlDeviceGetMigMode"):
            try:
                current, pending = api.nvmlDeviceGetMigMode(self.handle)
                require(current == 0, "MIG attribution unsupported")
            except getattr(api, "NVMLError_NotSupported", type("NeverRaised", (Exception,), {})):
                pass
        return self.identity

    def sample(self, processes):
        by_pid = {}
        for name in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            for row in getattr(self.api, name)(self.handle):
                if row.pid not in processes:
                    continue
                value = row.usedGpuMemory
                require(type(value) is int and 0 <= value < (2 ** 64 - 1),
                        f"NVML per-process memory unavailable for PID {row.pid}")
                require(value != getattr(self.api, "NVML_VALUE_NOT_AVAILABLE", None),
                        "NVML_VALUE_NOT_AVAILABLE")
                # APIs report total app memory, not additive compute/graphics components.
                by_pid[row.pid] = max(by_pid.get(row.pid, 0), value)
        return {"vram_bytes": sum(by_pid.values()), "vram_by_pid": by_pid}

    def close(self):
        if self.initialized:
            self.initialized = False
            self.api.nvmlShutdown()


class ResourceMonitor:
    """One monitor per process phase. Synchronous samples, child runs concurrently.

    Errors are sticky: partial peaks are retained, but finalizer requires complete
    measurement. Expected process exits are notices, not fabricated zero samples.
    """
    def __init__(self, identity, *, interval_sec=1.0, ram_factory=PsutilBackend,
                 gpu_factory=None, output_path=None, kind="MEASURED", monotonic=time.monotonic,
                 wall_clock=timestamp):
        require(type(interval_sec) in (int, float) and math.isfinite(interval_sec) and interval_sec > 0,
                "invalid sampling interval")
        if kind == "INFRASTRUCTURE_SMOKE":
            require(set(identity) == {"smoke_id", "phase"}, "smoke identity fields incomplete")
            require(isinstance(identity["smoke_id"], str) and
                    re.fullmatch(r"[0-9a-f]{32}", identity["smoke_id"]) and
                    identity["phase"] in ("cpu", "gpu"), "invalid smoke identity")
        else:
            require(set(identity) == {"branch", "seed", "attempt_id", "phase", "configuration_hash"},
                    "monitor identity fields incomplete")
            require(identity["branch"] in ("base", "bigru") and type(identity["seed"]) is int and
                    0 <= identity["seed"] < 15 and identity["phase"] in ("train", "final_eval"), "invalid monitor identity")
        self.identity, self.interval_sec = dict(identity), float(interval_sec)
        self.ram_factory, self.gpu_factory = ram_factory, gpu_factory
        self.output_path, self.monotonic, self.wall_clock = output_path, monotonic, wall_clock
        self.ram = self.gpu = None
        self.closed = self.begun = False
        self.data = {"kind": kind, **identity, "resource_method": METHOD,
                     "duration_policy": ("infrastructure-process-v1" if kind == "INFRASTRUCTURE_SMOKE" else DURATION_POLICY),
                     "monitor_interval_sec": float(interval_sec),
                     "monitor_samples": 0, "samples": [], "errors": [], "gpu": None,
                     "peak_ram_mib": None, "peak_vram_mib": None, "measurement_status": "unavailable"}

    def error(self, resource, exc):
        item = {"resource": resource, "reason": str(exc)}
        if item not in self.data["errors"]:
            self.data["errors"].append(item)

    def begin(self):
        require(not self.begun, "monitor cannot be reused across attempts/phases")
        self.begun = True
        self.data.update(started_timestamp=self.wall_clock(), started_monotonic=self.monotonic())

    def start(self, pid):
        self.data["root_pid"] = pid
        try:
            self.ram = self.ram_factory()
            self.ram.bind(pid)
        except Exception as exc:
            self.error("ram", exc)
            self.ram = None
        try:
            require(self.gpu_factory is not None, "NVML backend/mapping unavailable")
            self.gpu = self.gpu_factory()
            self.data["gpu"] = self.gpu.open()
        except Exception as exc:
            self.error("vram", exc)
            if self.gpu is not None:
                try: self.gpu.close()
                except Exception as cleanup: self.error("vram", cleanup)
            self.gpu = None
        self.sample()

    def sample(self):
        require(self.begun and not self.closed, "monitor not active")
        row = {"elapsed_sec": self.monotonic() - self.data["started_monotonic"],
               "ram_bytes": None, "vram_bytes": None, "processes": {}, "rss_by_pid": {}, "vram_by_pid": {}}
        if self.ram is not None:
            try:
                ram = self.ram.sample()
                row.update(ram_bytes=ram["rss_bytes"], processes=ram["processes"],
                           rss_by_pid=ram["rss_by_pid"], notices=ram["notices"])
                for error in ram["errors"]: self.error("ram", error)
            except Exception as exc: self.error("ram", exc)
        if self.gpu is not None and row["processes"]:
            try:
                gpu = self.gpu.sample(row["processes"])
                require(all(self.ram.same_process(pid, created) for pid, created in row["processes"].items()),
                        "process identity changed during GPU sample")
                row.update(vram_bytes=gpu["vram_bytes"], vram_by_pid=gpu["vram_by_pid"])
            except Exception as exc: self.error("vram", exc)
        self.data["samples"].append(row)
        self.data["monitor_samples"] += 1
        for key, field in (("ram_bytes", "peak_ram_mib"), ("vram_bytes", "peak_vram_mib")):
            if row[key] is not None:
                self.data[field] = max(self.data[field] or 0, row[key] / MIB)

    def finish(self, outcome):
        if self.closed:
            return self.data
        self.closed = True
        self.data.update(finished_timestamp=self.wall_clock(), finished_monotonic=self.monotonic(),
                         process_outcome={"state": outcome.state, "returncode": outcome.returncode})
        self.data["duration_sec"] = self.data["finished_monotonic"] - self.data["started_monotonic"]
        if self.gpu is not None:
            try: self.gpu.close()
            except Exception as exc: self.error("vram", exc)
        for key in ("peak_ram_mib", "peak_vram_mib"):
            if self.data[key] is None: self.error(key, "no valid sample")
        self.data["measurement_status"] = "complete" if not self.data["errors"] else "unavailable"
        if self.output_path is not None:
            _atomic_write(Path(self.output_path), _encode(self.data))
        return self.data
