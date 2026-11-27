"""Opt-in Kaggle infrastructure smoke. No project data, Trainer, model or evaluation.

Prepared in Phase 6A; execute only on the target machine in Phase 6B.
"""
import argparse
import importlib.metadata as md
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import uuid

from .preflight import require
from .monitor import match_cuda_uuids
from .result_manager import _atomic_write, _encode


def _cuda_uuid_input(properties):
    value = getattr(properties, "uuid", None)
    if value is None or isinstance(value, (str, bytes, bool, int, uuid.UUID)):
        return value
    return str(value) if type(value).__str__ is not object.__str__ else value


def probe():
    import torch
    import torch_geometric
    from torch_geometric.nn import global_add_pool
    from torch_scatter import scatter_add
    import pynvml
    result = {"python":platform.python_version(), "packages":{name:md.version(name) for name in
              ("torch","torch-geometric","torch-scatter","esm","psutil","nvidia-ml-py")},
              "cuda_available":torch.cuda.is_available(), "visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
    require(result["cuda_available"], "CUDA unavailable")
    x = torch.tensor([[1.],[2.]])
    index = torch.tensor([0,0])
    require(scatter_add(x,index,dim=0).item() == 3 and global_add_pool(x,index).item() == 3, "CPU PyG/scatter operator failed")
    require(scatter_add(x.cuda(),index.cuda(),dim=0).item() == 3 and
            global_add_pool(x.cuda(),index.cuda()).item() == 3, "GPU PyG/scatter operator failed")
    uuids = [_cuda_uuid_input(torch.cuda.get_device_properties(i)) for i in range(torch.cuda.device_count())]
    pynvml.nvmlInit()
    try:
        inventory = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            identifier = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(identifier,bytes): identifier = identifier.decode()
            inventory.append(identifier)
        uuids, inventory = match_cuda_uuids(uuids, inventory)
        result["cuda_logical_uuids"] = uuids
        result["nvml_uuids"] = inventory
    finally:
        pynvml.nvmlShutdown()
    return result


def workload(gpu=False):
    ram = bytearray(8 * 1024 * 1024)
    ram[0] = 1
    if gpu:
        import torch
        tensor = torch.ones(1024 * 1024, device="cuda:0")
        torch.cuda.synchronize()
    end = time.monotonic() + 3
    while time.monotonic() < end:
        sum(range(10000))
        time.sleep(.02)
    if gpu:
        del tensor
        torch.cuda.empty_cache()


def smoke(output, *, prober=None, executor=None, monitor_factory=None):
    from .monitor import ResourceMonitor, NvmlBackend
    from .run_experiments import execute_process, _check_workspace, ProcessOutcome
    prober = prober or probe
    executor = executor or execute_process
    monitor_factory = monitor_factory or ResourceMonitor
    output = Path(output).resolve()
    _check_workspace(output, Path(__file__).resolve().parents[1])
    require(not output.exists(), "use a fresh infrastructure smoke directory")
    output.mkdir(parents=True)
    report = {"kind":"INFRASTRUCTURE_SMOKE", "smoke_id":uuid.uuid4().hex,
              "runtime_acceptance":False, "checks":{}}
    try:
        report["checks"]["imports_operators_mapping"] = prober()
        gpu_uuid = report["checks"]["imports_operators_mapping"]["cuda_logical_uuids"][0]
        report["disk"] = shutil.disk_usage(output)._asdict()
        testfile = output / "filesystem_probe.json"
        _atomic_write(testfile, _encode({"filesystem":"ok"}))
        require(testfile.read_bytes() == _encode({"filesystem":"ok"}), "filesystem roundtrip failed")
        for phase in ("cpu", "gpu"):
            identity = {"smoke_id":report["smoke_id"], "phase":phase}
            monitor = monitor_factory(identity, interval_sec=.1, output_path=output/f"{phase}_resources.json",
                kind="INFRASTRUCTURE_SMOKE", gpu_factory=lambda: NvmlBackend(logical_id=0, visible_devices=gpu_uuid, expected_uuid=gpu_uuid))
            outcome = ProcessOutcome("launch_error", None, "smoke executor did not complete")
            try:
                outcome = executor([sys.executable,"-B","-m","experiments.kaggle_smoke","--workload",phase],
                    environment={**os.environ,"CUDA_VISIBLE_DEVICES":gpu_uuid,"PYTHONDONTWRITEBYTECODE":"1"},
                    cwd=Path(__file__).resolve().parents[1],log_path=output/f"{phase}.log",timeout=60,monitor=monitor)
            finally:
                if monitor.begun and not monitor.closed:
                    monitor.finish(outcome)
            require(outcome.state == "exited" and outcome.returncode == 0 and monitor.closed, "workload/monitor cleanup failed")
            from .production import read
            evidence = read(output/f"{phase}_resources.json")
            require(evidence.get("kind") == "INFRASTRUCTURE_SMOKE" and
                    all(evidence.get(k) == v for k,v in identity.items()) and
                    evidence.get("process_outcome") == {"state":"exited", "returncode":0} and
                    evidence.get("errors") == [], "smoke resource identity/outcome mismatch")
            require(evidence["measurement_status"] == "complete" and evidence["peak_ram_mib"] > 0, "resource evidence incomplete")
            if phase == "gpu":
                require(evidence["peak_vram_mib"] > 0, "no per-PID GPU allocation observed")
            report["checks"][phase] = {"status":"PASS","root_pid":evidence["root_pid"], "monitor_closed":monitor.closed}
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    _atomic_write(output/"smoke.json",_encode(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--workload", choices=("cpu","gpu"))
    args = parser.parse_args(argv)
    require(platform.system() == "Linux", "this opt-in smoke is for the Linux target")
    if args.workload:
        workload(args.workload == "gpu")
        return 0
    require(args.output is not None, "--output required")
    result = smoke(args.output)
    print(_encode(result).decode("utf-8"))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__": raise SystemExit(main())
