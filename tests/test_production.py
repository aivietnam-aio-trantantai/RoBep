"""Production wiring via DI only. Temporary documents are test doubles, not approvals.

No real source adapter, Trainer, evaluator or measured resource backend is executed.
"""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import zipfile

from experiments import production as p
from experiments.config import ExperimentConfig, load_config
from experiments.pipeline import tool_hash, run_handoff, _run_pipeline
from experiments.preflight import sha256_file
from experiments.result_manager import ValidationError, _encode
from experiments.run_experiments import RealExecutionLocked, schedule, ProcessOutcome
from experiments.worker import GUARDS, RoBepAdapter
from experiments.package_handoff import FILES, build
from test_preflight import Fixture, REPO
from test_worker import FakeAdapter, predictions

VALIDATE_REQUEST = p.validate_request


class ProductionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="robep-6a-di-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.f = Fixture(self.root)
        self.workspace = self.root / "outputs"
        values = copy.deepcopy(self.f.config.values)
        values["versions"] = {k:"3.11.0" if k == "python" else "1.0" for k in values["versions"]}
        values["monitor"] = dict(interval_sec=1.0,resource_policy="approved-production",duration_policy="approved-production",gpu_uuid="GPU-A",required=["ram","vram","duration"])
        values["paths"].update(artifacts=str(self.workspace),results=str(self.workspace/"results"),state=str(self.workspace/"state"))
        manifest = copy.deepcopy(self.f.manifest)
        manifest["cache"]["provenance"]["kind"] = "test-double"
        values["cache_hash"] = p.digest(manifest["cache"])
        manifest.update(test_labels={"z_Z":[0,1]},evaluation_inputs={"epitopes/data_splits.json":sha256_file(self.f.split_path)},
                        patch_provenance={"patch_hash":values["patch_hash"],"method":"test-double","evidence_sha256":"e"*64})
        self.values, self.manifest = values,manifest
        self.config = ExperimentConfig.from_mapping(values,self.root)
        self.source = dict(source_sha=values["source_sha"],repo_head="d"*40,repository=str(self.f.repo))
        self.config_path, self.manifest_path, self.bundle_path = (self.root/n for n in ("config.json","manifest.json","handoff.json"))
        p.write(self.config_path,values); p.write(self.manifest_path,manifest)
        approvals = {name:dict(scope="production",status="approved",approval_id="test-double-only",reviewer="unit-test",
            timestamp="2026-11-26T00:00:00+07:00",evidence_sha256="e"*64,configuration_hash=p.digest(values),
            manifest_hash=p.digest(manifest),source_sha=values["source_sha"]) for name in p.APPROVALS}
        approvals["runtime_acceptance"]["runner_hash"] = tool_hash()
        approvals["runtime_hooks"]["policies"] = {k:"approved-production" for k in p.POLICIES}
        approvals["evaluation_policy"]["policy"] = "all-30-checkpoints-before-test"
        self.bundle = dict(kind="PRODUCTION_HANDOFF",config=dict(path="config.json",sha256=sha256_file(self.config_path)),
                           manifest=dict(path="manifest.json",sha256=sha256_file(self.manifest_path)),approvals=approvals)
        self.save_bundle()
        self.handoff = self.load()
        self.request = p.make_request(self.handoff,self.workspace,schedule(self.config)[0])

    def save_bundle(self):
        p.write(self.bundle_path,self.bundle)
        self.checksum = sha256_file(self.bundle_path)

    def load(self):
        return p.load_handoff(self.bundle_path,self.checksum,source_verifier=lambda *a:self.source)

    def validated(self,request):
        return VALIDATE_REQUEST(request,loader=lambda *a:self.load())

    def test_loader_missing_approval_manifest_invalid_config_and_fixture(self):
        self.assertEqual(self.load().config.values,self.values)
        original = copy.deepcopy(self.bundle)
        for name in p.APPROVALS:
            self.bundle = copy.deepcopy(original); del self.bundle["approvals"][name]; self.save_bundle()
            with self.subTest(missing=name), self.assertRaises(ValidationError): self.load()
        self.bundle=copy.deepcopy(original)
        self.bundle["manifest"]["path"]="missing.json"; self.save_bundle()
        with self.assertRaises(OSError): self.load()
        self.bundle=copy.deepcopy(original); self.save_bundle()
        for key,value in (("k",8),("n_antigens",None),("versions",dict(self.values["versions"],torch="MOCK"))):
            values=copy.deepcopy(self.values); values[key]=value; p.write(self.config_path,values)
            self.bundle["config"]["sha256"]=sha256_file(self.config_path); self.save_bundle()
            with self.subTest(invalid=key), self.assertRaises(ValidationError): self.load()

    def test_request_is_bound_and_output_isolated(self):
        self.assertEqual(self.validated(self.request).values,self.values)
        for key,value in (("kind","MOCK_PHASE3"),("seed",True),("attempt_id","../escape"),
                          ("configuration_hash","0"*64),("policies",{"train":"approved-fixture"}),
                          ("workspace",str(REPO)),("extra",True)):
            request=copy.deepcopy(self.request); request[key]=value
            with self.subTest(key=key), self.assertRaises(ValidationError): self.validated(request)
        with self.assertRaises(ValidationError): p.load_handoff(self.bundle_path,"0"*64)

    def test_all_public_execution_boundaries_remain_locked(self):
        # Kiem CO CHE khoa, khong kiem trang thai hien tai cua repo: RELEASED da
        # mo tu 2026-11-27 (plan.md muc 12), nen test tu dong khoa lai.
        with patch.object(p,"RELEASED",False), patch.object(p,"validate_request",side_effect=self.validated), patch.object(RoBepAdapter,"_import_source") as source:
            for operation in (lambda:p.train_worker(self.request),lambda:p.evaluation_worker(self.request),
                              lambda:p.finalizer(self.request,"missing"),lambda:p.launch(self.request,"train"),
                              lambda:run_handoff(None,None,self.workspace),lambda:RoBepAdapter(REPO).import_source()):
                with self.subTest(operation=operation),self.assertRaises(RealExecutionLocked): operation()
            source.assert_not_called()
            self.assertEqual(p.main(["train","missing.json"]),2)
        self.assertFalse(self.workspace.exists())

    def test_worker_reuses_seven_guards_and_routes_attempt(self):
        # Fake adapter supplied only through test patching; real lock is not a config option.
        adapter=FakeAdapter(self.f); adapter.fixture_only=False; adapter.root=self.workspace
        p.write(self.f.cache/"manifest.json",self.manifest["cache"])
        self.f.environment.update(self.values["versions"])
        def preflight(config,manifest):
            rows=self.f.preflight(config,manifest)
            rows["source"]["observed"].update(self.source)
            return rows
        with patch.object(p,"require_runtime"),patch.object(p,"validate_request",side_effect=self.validated):
            completion=p.train_worker(self.request,adapter=adapter,preflight_runner=preflight)
        self.assertEqual(completion["phase"],"train_complete",completion)
        self.assertEqual(set(completion["guards"]),set(GUARDS))
        self.assertTrue(all(v["status"]=="PASS" for v in completion["guards"].values()))
        self.assertEqual((adapter.created,adapter.trained),(1,1))
        self.assertEqual(adapter.threads,2)
        self.assertEqual(adapter.output_root,self.workspace/self.request["attempt_id"])
        self.assertNotIn("auprc",completion)
        self.assertEqual([x["event"] for x in completion["evaluation_events"]],["validation","test_deferred","test_deferred"])
        # Production request + fixture adapter is rejected before construction.
        adapter.fixture_only=True; adapter.created=0
        with patch.object(p,"require_runtime"),patch.object(p,"validate_request",side_effect=self.validated):
            rejected=p.train_worker(self.request,adapter=adapter,preflight_runner=preflight)
        self.assertEqual(rejected["phase"],"failed"); self.assertEqual(adapter.created,0)

    def test_launcher_uses_guarded_module_and_uuid_environment(self):
        executor=Mock(return_value=ProcessOutcome("exited",0)); monitor=Mock(return_value=object())
        with patch.object(p,"require_runtime"),patch.object(p,"validate_request",side_effect=self.validated):
            p.launch(self.request,"train",executor=executor,monitor_factory=monitor)
        args,kwargs=executor.call_args
        self.assertIn("experiments.production",args[0]); self.assertNotIn("main.py",args[0])
        self.assertEqual(kwargs["environment"]["CUDA_VISIBLE_DEVICES"],"GPU-A")
        self.assertEqual(kwargs["environment"]["PYTHONHASHSEED"],"0")
        self.assertEqual(kwargs["monitor"],monitor.return_value)
        self.assertEqual(monitor.call_args.args[1]["phase"],"train")
        self.assertTrue(kwargs["log_path"].is_relative_to(self.workspace/self.request["attempt_id"]))

    def test_evaluator_uses_locked_auprc_checkpoint_and_persists_raw_predictions(self):
        from experiments.artifact_validator import validate_checkpoint
        request=copy.deepcopy(self.request); request["evaluation_dir"]="eval_"+"1"*32
        directory=self.workspace/request["attempt_id"]
        checkpoint_path=directory/"model/best_auprc_model.bin"
        checkpoint_path.parent.mkdir(parents=True)
        checkpoint_path.write_bytes(b"DI test weights; not a real checkpoint")
        adapter=FakeAdapter(self.f); adapter.fixture_only=False
        original_parse=adapter.parse_args
        def parse(argv):
            args=original_parse(argv); args.encoder="esmc"; return args
        adapter.parse_args=parse; adapter.make_model=lambda args:adapter.model
        original_reader=adapter.read_checkpoint
        adapter.read_checkpoint=lambda path:{**original_reader(path),"threshold":.37}
        adapter.evaluate=Mock(return_value=predictions())
        provenance={k:request[k] for k in ("seed","branch","configuration_hash")}
        provenance["source_sha"]=self.values["source_sha"]
        checkpoint=validate_checkpoint(self.workspace,checkpoint_path,sha256_file(checkpoint_path),adapter.model,
                                       provenance,provenance,reader=adapter.read_checkpoint)
        lock=directory/"checkpoint_lock.json"; p.write(lock,checkpoint)
        p.write(directory/"completion.json",dict(checkpoint=checkpoint,checkpoint_lock=str(lock)))
        with patch.object(p,"require_runtime"),patch.object(p,"validate_request",side_effect=self.validated), \
             patch.object(p,"finalizer",return_value={"phase":"train_complete"}) as guards, \
             patch("experiments.preflight.inspect_environment",return_value={**self.values["versions"],
                   "environment":self.values["environment"],"bce_file":str(self.f.repo/"src/bce/__init__.py")}):
            result=p.evaluation_worker(request,adapter=adapter)
        self.assertEqual(result["result"],predictions())
        self.assertEqual(result["artifact_kind"],"PRODUCTION")
        self.assertEqual(adapter.evaluate.call_args.kwargs["threshold"],.37)
        self.assertEqual(adapter.evaluate.call_args.kwargs["model_path"],checkpoint_path)
        self.assertEqual((adapter.evaluate.call_args.kwargs["split"],adapter.evaluate.call_args.kwargs["k"]),("test",7))
        guards.assert_called_once()
        self.assertTrue((directory/request["evaluation_dir"]/"evaluation.json").exists())

    def test_production_finalizer_dispatch_requires_measured_and_guards(self):
        from experiments.finalizer import _validate_resources
        with self.assertRaisesRegex(ValidationError,"MEASURED"):
            _validate_resources({"kind":"MOCK_PHASE4"},{},self.values["monitor"],kind="MEASURED")
        with self.assertRaisesRegex(ValidationError,"incomplete"):
            _validate_resources({"kind":"MEASURED","measurement_status":"unavailable","errors":["missing"]},
                                {},self.values["monitor"],kind="MEASURED")
        with patch.object(p,"require_runtime"),patch.object(p,"validate_request",side_effect=self.validated), \
             patch("experiments.finalizer._finalize",return_value={"phase":"train_complete"}) as core:
            p.finalizer(self.request,"completion.json")
            self.assertEqual(core.call_args.kwargs["resource_kind"],"MEASURED")
            self.assertEqual(core.call_args.kwargs["worker_kind"],"PRODUCTION")
            self.assertEqual(core.call_args.kwargs["artifact_kind"],"PRODUCTION")
        self.assertFalse((REPO/"results/runs").exists())

    def test_shared_pipeline_selects_production_backend_without_fixture_prepare(self):
        backend=p.ProductionBackend(self.handoff)
        with patch.object(p,"require_runtime"),patch("experiments.pipeline.verify_source",return_value=self.source), \
             patch("experiments.pipeline.fixtures.prepare",side_effect=AssertionError("fixture prepare forbidden")):
            result=_run_pipeline(self.config,self.workspace,max_steps=0,backend=backend,collector=REPO/"results/collect.py")
        self.assertEqual((result["artifact_kind"],result["steps"]),("PRODUCTION",0))
        self.assertTrue((self.workspace/"PRODUCTION_seal.json").exists())
        self.assertFalse((self.workspace/"MOCK_config.json").exists())

    def test_adapter_output_binding_restored_and_eval_save_disabled(self):
        adapter=RoBepAdapter(REPO); adapter.output_root=self.workspace
        module=SimpleNamespace(BASE_DIR=REPO)
        adapter.trainer_module=module
        def construct(args):
            self.assertEqual(module.BASE_DIR,self.workspace)
            return SimpleNamespace(results_dir=self.workspace/"results",model_dir=self.workspace/"models",
                                   best_auprc_model_path=self.workspace/"models/best_auprc_model.bin")
        adapter.main=SimpleNamespace(Trainer=construct)
        adapter.make_trainer(SimpleNamespace()); self.assertEqual(module.BASE_DIR,REPO)
        adapter.main.Trainer=Mock(side_effect=ValueError("constructor failed"))
        with self.assertRaises(ValueError): adapter.make_trainer(SimpleNamespace())
        self.assertEqual(module.BASE_DIR,REPO)
        evaluator=Mock(return_value=predictions())
        with patch.dict("sys.modules",{"bce.utils.results":SimpleNamespace(evaluate_model=evaluator)}):
            adapter.evaluate(model_path="selected",split="test")
        self.assertFalse(evaluator.call_args.kwargs["save_results"])

    def test_zip_inventory_excludes_runtime_and_contains_all_tooling(self):
        output=self.root/"tooling.zip"
        result=build(REPO,output)
        self.assertEqual(result["sha256"],sha256_file(output))
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(set(archive.namelist()),set(FILES)|{"TOOLING_INVENTORY.json"})
            self.assertFalse(any(n.startswith(("src/",".git/","data/","results/")) or "__pycache__" in n for n in archive.namelist()))
        for name in ("HANDOFF.md","PHASE6A_REPORT.md","PHASE6B_UUID_FIX_REPORT.md","PHASE6B_SMOKE_FIX_REPORT.md",
                     "experiments/production.py","experiments/kaggle_smoke.py","tests/test_gpu_uuid.py","tests/test_smoke_monitor.py"):
            self.assertIn(name,result["inventory"])


if __name__ == "__main__": unittest.main()
