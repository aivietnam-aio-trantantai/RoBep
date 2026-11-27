"""Infrastructure orchestration with real monitor logic and injected OS/GPU APIs."""
from pathlib import Path
import tempfile
import unittest

from experiments.kaggle_smoke import smoke
from experiments.monitor import ResourceMonitor, PsutilBackend, NvmlBackend
from experiments.result_manager import ValidationError, _loads, _encode
from experiments.run_experiments import ProcessOutcome
from test_monitor import FakePsutil, FakeNvml, run_identity


class SmokeMonitorTests(unittest.TestCase):
    def test_identity_domains_remain_strict(self):
        for phase in ("cpu","gpu"):
            m=ResourceMonitor({"smoke_id":"a"*32,"phase":phase},kind="INFRASTRUCTURE_SMOKE")
            self.assertNotIn("branch",m.data)
            self.assertNotIn("seed",m.data)
            self.assertNotIn("configuration_hash",m.data)
        for identity in ({"phase":"cpu"},{"smoke_id":"","phase":"cpu"},
                         {"smoke_id":"a"*32,"phase":"train"},run_identity(),
                         {"smoke_id":"a"*32,"phase":"gpu","seed":0}):
            with self.subTest(identity=identity),self.assertRaises(ValidationError):
                ResourceMonitor(identity,kind="INFRASTRUCTURE_SMOKE")
        for kind in ("MEASURED","MOCK_PHASE4"):
            for field in run_identity():
                identity=run_identity(); del identity[field]
                with self.subTest(kind=kind,field=field),self.assertRaises(ValidationError):
                    ResourceMonitor(identity,kind=kind)
            with self.assertRaises(ValidationError):
                ResourceMonitor({"smoke_id":"a"*32,"phase":"cpu"},kind=kind)

    def test_full_orchestration_lifecycle_and_failure_cleanup(self):
        for scenario in ("success","nonzero","timeout","exception","backend_error","tampered_identity"):
            with self.subTest(scenario=scenario),tempfile.TemporaryDirectory() as root:
                monitors=[]; apis=[]; calls=[]
                def factory(identity,**kwargs):
                    api=FakeNvml(); apis.append(api)
                    if identity["phase"]=="cpu": api.compute=[]; api.graphics=[]
                    if scenario=="backend_error":
                        api.nvmlDeviceGetComputeRunningProcesses=lambda handle: (_ for _ in ()).throw(RuntimeError("DI unavailable"))
                    kwargs["gpu_factory"]=lambda:NvmlBackend(logical_id=0,visible_devices="GPU-A",expected_uuid="GPU-A",api=api)
                    kwargs["ram_factory"]=lambda:PsutilBackend(FakePsutil())
                    m=ResourceMonitor(identity,**kwargs); monitors.append(m); return m
                def executor(argv,**kwargs):
                    phase=argv[-1]; calls.append(phase)
                    self.assertEqual(kwargs["environment"]["CUDA_VISIBLE_DEVICES"],"GPU-A")
                    m=kwargs["monitor"]; m.begin(); m.start(10); m.sample()
                    if scenario=="exception": raise RuntimeError("DI executor failure")
                    outcome=ProcessOutcome("timeout" if scenario=="timeout" else "exited",7 if scenario=="nonzero" else 0)
                    m.finish(outcome)
                    if scenario=="tampered_identity":
                        data=_loads(m.output_path.read_text()); data["smoke_id"]="b"*32
                        m.output_path.write_bytes(_encode(data))
                    return outcome
                output=Path(root)/"smoke"
                report=smoke(output,prober=lambda:{"cuda_logical_uuids":["GPU-A"]},executor=executor,monitor_factory=factory)
                self.assertEqual(report["status"],"PASS" if scenario=="success" else "FAIL",report)
                self.assertFalse(report["runtime_acceptance"])
                self.assertEqual(calls,["cpu","gpu"] if scenario=="success" else ["cpu"])
                self.assertEqual(_loads((output/"smoke.json").read_text()),report)
                for m,api in zip(monitors,apis):
                    self.assertTrue(m.closed); self.assertEqual(api.closed,1)
                    m.finish(ProcessOutcome("exited",0)); self.assertEqual(api.closed,1)
                    self.assertTrue(m.output_path.exists())
                    self.assertEqual(m.data["smoke_id"],report["smoke_id"])
                    self.assertEqual(m.data["duration_policy"],"infrastructure-process-v1")
                if scenario=="success":
                    self.assertEqual(monitors[0].data["peak_vram_mib"],0)
                    self.assertGreater(monitors[1].data["peak_vram_mib"],0)

    def test_probe_failure_starts_no_monitor_or_executor(self):
        def forbidden(*args,**kwargs): self.fail("must not execute after probe failure")
        def failed(): raise RuntimeError("probe unavailable")
        with tempfile.TemporaryDirectory() as root:
            result=smoke(Path(root)/"smoke",prober=failed,executor=forbidden,monitor_factory=forbidden)
            self.assertEqual(result["status"],"FAIL")
            self.assertIn("probe unavailable",result["error"])

    def test_infrastructure_resources_cannot_publish_canonical_success(self):
        from test_finalizer import FinalizerTests
        from experiments.finalizer import _validate_resources
        f=FinalizerTests(); f.setUp()
        try:
            # Even with scientific identity copied in, the infrastructure domain is rejected.
            f.change_resource("kind","INFRASTRUCTURE_SMOKE")
            with self.assertRaisesRegex(ValidationError,"domain"):
                f.finalize()
            self.assertFalse(f.manager.scan().completed)
            payload=_loads(f.resources["train"].read_text())
            with self.assertRaisesRegex(ValidationError,"MEASURED"):
                _validate_resources(payload,{k:payload[k] for k in run_identity()},f.f.config.values["monitor"],kind="MEASURED")
        finally: f.doCleanups()
