"""Injected psutil/NVML/clock tests; lifecycle uses harmless stdlib CPU children."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.config import monitor_config
from experiments.monitor import MIB, NvmlBackend, PsutilBackend, ResourceMonitor, resolve_gpu
from experiments.result_manager import ValidationError, _loads, _encode
from experiments.run_experiments import execute_process, ProcessOutcome, launch_fixture_worker


class FakePsutil:
    class NoSuchProcess(Exception): pass
    class AccessDenied(Exception): pass
    def __init__(self):
        self.rows = {10: dict(birth=1, rss=10*MIB, children=[])}
    def Process(self, pid):
        api = self
        if pid not in self.rows: raise self.NoSuchProcess(pid)
        row = self.rows[pid]
        class Process:
            def create_time(self):
                if row.get("denied"): raise api.AccessDenied(pid)
                return row["birth"]
            def children(self, recursive=True):
                return [api.Process(i) for i in row["children"]]
            def memory_info(self):
                if row.get("memory_denied"): raise api.AccessDenied(pid)
                return SimpleNamespace(rss=row["rss"])
        process = Process()
        process.pid = pid
        return process


class FakeNvml:
    NVML_VALUE_NOT_AVAILABLE = 2**64-1
    def __init__(self):
        self.compute = [(10, 20*MIB), (99, 500*MIB)]
        self.graphics = [(10, 20*MIB)]
        self.closed = 0
    def nvmlInit(self): pass
    def nvmlShutdown(self): self.closed += 1
    def nvmlDeviceGetCount(self): return 2
    def nvmlDeviceGetHandleByIndex(self, i): return i
    def nvmlDeviceGetUUID(self, h): return ["GPU-A", "GPU-B"][h]
    def nvmlDeviceGetName(self, h): return "MOCK GPU"
    def nvmlDeviceGetComputeRunningProcesses(self, h):
        return [SimpleNamespace(pid=p, usedGpuMemory=v) for p,v in self.compute]
    def nvmlDeviceGetGraphicsRunningProcesses(self, h):
        return [SimpleNamespace(pid=p, usedGpuMemory=v) for p,v in self.graphics]


def run_identity(phase="train"):
    return dict(branch="base", seed=0, attempt_id="MOCK_resource", phase=phase, configuration_hash="a"*64)


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.api = FakePsutil()
        self.ram = PsutilBackend(self.api)
        self.ram.bind(10)
        self.nvml = FakeNvml()
        self.gpu = NvmlBackend(logical_id=0, visible_devices="GPU-A", expected_uuid="GPU-A", api=self.nvml)

    def monitor(self, **kwargs):
        return ResourceMonitor(run_identity(), ram_factory=lambda: self.ram,
            gpu_factory=lambda: self.gpu, kind="MOCK_PHASE4", **kwargs)

    def test_one_process_rss(self): self.assertEqual(self.ram.sample()["rss_bytes"], 10*MIB)
    def test_tree_total_same_sample(self):
        self.api.rows[10]["children"] = [11]
        self.api.rows[11] = dict(birth=2, rss=5*MIB, children=[])
        self.assertEqual(self.ram.sample()["rss_bytes"], 15*MIB)
    def test_peak_not_sum_of_individual_peaks(self):
        self.api.rows[10]["children"] = [11]
        self.api.rows[11] = dict(birth=2, rss=5*MIB, children=[])
        m = self.monitor()
        m.begin(); m.start(10)
        self.api.rows[10]["rss"] = 2*MIB
        self.api.rows[11]["rss"] = 20*MIB
        m.sample()
        result = m.finish(ProcessOutcome("exited", 0))
        self.assertEqual(result["peak_ram_mib"], 22)
        self.assertNotEqual(result["peak_ram_mib"], 30)
    def test_exited_process_not_zero(self):
        del self.api.rows[10]
        sample = self.ram.sample()
        self.assertIsNone(sample["rss_bytes"])
        self.assertTrue(sample["notices"])
    def test_access_denied(self):
        self.api.rows[10]["memory_denied"] = True
        sample = self.ram.sample()
        self.assertIsNone(sample["rss_bytes"])
        self.assertIn("AccessDenied", str(sample["errors"]))
    def test_pid_reuse_excluded(self):
        self.api.rows[10]["birth"] = 9
        sample = self.ram.sample()
        self.assertIsNone(sample["rss_bytes"])
        self.assertIn("PID reuse", str(sample["errors"]))
    def test_reparented_known_child_retained(self):
        self.api.rows[10]["children"] = [11]
        self.api.rows[11] = dict(birth=2, rss=MIB, children=[])
        self.ram.sample()
        del self.api.rows[10]
        self.assertEqual(self.ram.sample()["rss_bytes"], MIB)
    def test_vram_correct_pid_and_no_double_count(self):
        self.gpu.open()
        sample = self.gpu.sample({10: 1})
        self.assertEqual(sample["vram_bytes"], 20*MIB)
        self.assertNotIn(99, sample["vram_by_pid"])
        self.gpu.close()
    def test_vram_tree_sum(self):
        self.gpu.open()
        self.nvml.compute.append((11, 4*MIB))
        self.assertEqual(self.gpu.sample({10: 1, 11: 2})["vram_bytes"], 24*MIB)
        self.gpu.close()
    def test_unavailable_nvml_value(self):
        self.gpu.open()
        self.nvml.compute = [(10, self.nvml.NVML_VALUE_NOT_AVAILABLE)]
        with self.assertRaises(ValidationError): self.gpu.sample({10: 1})
        self.gpu.close()
    def test_no_gpu_process_is_measured_zero_not_missing(self):
        self.gpu.open()
        self.assertEqual(self.gpu.sample({11: 2})["vram_bytes"], 0)
        self.gpu.close()
    def test_logical_physical_mapping(self):
        a = "GPU-f5866aa6-32f0-c6cf-f890-7759ed656345"
        b = "GPU-2ee1a98a-8205-7204-e5e6-10d5069a2eeb"
        inventory = [{"uuid": a, "index": 0}, {"uuid": b, "index": 1}]
        mapped = resolve_gpu(0, "1,0", inventory, cuda_ordinal_uuids=[a, b])
        self.assertEqual(mapped["index"], 1)
        self.assertEqual(resolve_gpu(1, f"{b},{a}", inventory)["uuid"], a)
    def test_numeric_mapping_not_assumed(self):
        with self.assertRaisesRegex(ValidationError, "unresolved"):
            resolve_gpu(0, "0", [{"uuid": "GPU-A"}])
    def test_hidden_ambiguous_and_mig_gpu(self):
        for visible in ("", "-1", "MIG-123", "GPU-A,GPU-A", "GPU-"):
            with self.subTest(visible=visible), self.assertRaises(ValidationError):
                resolve_gpu(0, visible, [{"uuid": "GPU-A"}, {"uuid": "GPU-B"}])
    def test_nvml_failure_no_placeholder(self):
        self.nvml.nvmlInit = lambda: (_ for _ in ()).throw(RuntimeError("NVML unavailable"))
        m = self.monitor(); m.begin(); m.start(10)
        result = m.finish(ProcessOutcome("exited", 0))
        self.assertEqual(result["measurement_status"], "unavailable")
        self.assertIsNone(result["peak_vram_mib"])
    def test_partial_error_stays_unavailable(self):
        m = self.monitor(); m.begin(); m.start(10)
        self.api.rows[10]["memory_denied"] = True
        m.sample()
        self.api.rows[10]["memory_denied"] = False
        m.sample()
        self.assertEqual(m.finish(ProcessOutcome("exited", 0))["measurement_status"], "unavailable")
    def test_duration_uses_monotonic(self):
        ticks = iter([10, 10.1, 13])
        walls = iter(["2026-11-26T00:00:00+07:00", "2026-11-26T00:09:00+07:00"])
        m = self.monitor(monotonic=lambda: next(ticks), wall_clock=lambda: next(walls))
        m.begin(); m.start(10)
        self.assertEqual(m.finish(ProcessOutcome("exited", 0))["duration_sec"], 3)
    def test_interval_validated(self):
        for interval in (0, -1, float("inf"), True):
            with self.assertRaises(ValidationError): self.monitor(interval_sec=interval)
            with self.assertRaises(ValidationError): monitor_config({**monitor_config(), "interval_sec": interval})
    def test_no_valid_sample(self):
        m = self.monitor(); m.begin()
        result = m.finish(ProcessOutcome("launch_error", None))
        self.assertEqual(result["measurement_status"], "unavailable")
        self.assertIsNone(result["peak_ram_mib"])
    def test_backend_cleanup_exactly_once(self):
        m = self.monitor(); m.begin(); m.start(10)
        m.finish(ProcessOutcome("exited", 0)); m.finish(ProcessOutcome("exited", 0))
        self.assertEqual(self.nvml.closed, 1)

    def test_nvml_permission_error_is_unavailable(self):
        self.nvml.nvmlDeviceGetComputeRunningProcesses = lambda h: (_ for _ in ()).throw(PermissionError("denied"))
        m = self.monitor(); m.begin(); m.start(10)
        self.assertEqual(m.finish(ProcessOutcome("exited", 0))["measurement_status"], "unavailable")
        self.assertEqual(self.nvml.closed, 1)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="robep-phase4-life-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ram = PsutilBackend(FakePsutil())
        # CPU subprocess lifecycle only; backend values are explicitly fake.
        self.ram.bind = lambda pid: None
        self.ram.root = 10; self.ram.known = {10: 1}
        self.gpu_api = FakeNvml()
        self.monitor = ResourceMonitor(run_identity(), interval_sec=.03, ram_factory=lambda: self.ram,
            gpu_factory=lambda: NvmlBackend(logical_id=0, visible_devices="GPU-A", expected_uuid="GPU-A", api=self.gpu_api),
            output_path=self.root / "resource.json", kind="MOCK_PHASE4")
    def execute(self, code, timeout=5):
        return execute_process([sys.executable, "-B", "-c", code], environment=dict(os.environ),
            cwd=self.root, log_path=self.root / "worker.log", timeout=timeout, monitor=self.monitor)
    def check_closed(self):
        self.assertTrue(self.monitor.closed)
        self.assertEqual(self.gpu_api.closed, 1)
        self.assertTrue((self.root / "resource.json").is_file())
    def test_normal_and_interval(self):
        result = self.execute("import time; print('CPU fixture'); time.sleep(.2)")
        self.assertEqual(result.returncode, 0)
        self.assertGreater(self.monitor.data["monitor_samples"], 1)
        self.assertIn("CPU fixture", (self.root / "worker.log").read_text())
        self.check_closed()
    def test_worker_failure(self):
        self.assertEqual(self.execute("raise SystemExit(7)").returncode, 7)
        self.check_closed()
    def test_timeout(self):
        self.assertEqual(self.execute("import time; time.sleep(60)", timeout=.15).state, "timeout")
        self.check_closed()
    def test_interrupt(self):
        original = subprocess.Popen.wait
        calls = []
        def interrupted(process, *args, **kwargs):
            if not calls:
                calls.append(process)
                raise KeyboardInterrupt
            return original(process, *args, **kwargs)
        with patch.object(subprocess.Popen, "wait", interrupted):
            result = self.execute("import time; time.sleep(60)")
        self.assertEqual(result.state, "interrupted")
        self.assertIsNotNone(calls[0].poll())
        self.check_closed()
    def test_launch_failure_keeps_evidence(self):
        result = execute_process([str(self.root / "missing-executable")], environment=dict(os.environ),
            cwd=self.root, log_path=self.root / "worker.log", timeout=1, monitor=self.monitor)
        self.assertEqual(result.state, "launch_error")
        self.assertTrue(self.monitor.closed)
        self.assertIsNone(self.monitor.data["peak_ram_mib"])

    def test_phase3_launcher_monitor_identity_and_failure_evidence(self):
        from test_preflight import Fixture
        from test_worker import request_for
        with tempfile.TemporaryDirectory(prefix="robep-phase4-launch-source-") as source:
            request = request_for(Fixture(source))
            request["workspace"] = str(self.root)
            fixture_file = self.root / "fixture.py"
            fixture_file.write_text("# never executed: injected executor")
            def factory(identity, output_path):
                self.assertEqual(identity["attempt_id"], request["attempt_id"])
                self.assertEqual(identity["phase"], "train")
                return ResourceMonitor(identity, kind="MOCK_PHASE4", ram_factory=lambda: self.ram,
                    output_path=output_path)
            def executor(argv, **kwargs):
                request_on_disk = _loads(Path(argv[4]).read_text())
                payload = {key: request_on_disk[key] for key in ("kind", "attempt_id", "branch", "seed", "configuration_hash")}
                payload.update(phase="failed", exit_code=2)
                Path(request_on_disk["output"]).write_bytes(_encode(payload))
                monitor = kwargs["monitor"]
                monitor.begin(); monitor.start(10)
                outcome = ProcessOutcome("exited", 2)
                monitor.finish(outcome)
                return outcome
            result = launch_fixture_worker(request, fixture_file, executor=executor, monitor_factory=factory)
            self.assertEqual(result["completion"]["phase"], "failed")
            self.assertTrue(Path(result["resource_evidence_path"]).is_file())
