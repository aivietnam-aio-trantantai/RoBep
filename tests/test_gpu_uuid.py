"""UUID API doubles only: no CUDA, NVML, torch import or GPU workload."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from experiments.monitor import normalize_gpu_uuid, match_cuda_uuids, resolve_gpu
from experiments.kaggle_smoke import probe
from experiments.result_manager import ValidationError

A = "f5866aa6-32f0-c6cf-f890-7759ed656345"
B = "2ee1a98a-8205-7204-e5e6-10d5069a2eeb"


class GPUUUIDTests(unittest.TestCase):
    def test_normalize_full_uuid_with_and_without_prefix(self):
        for value in (A, "GPU-"+A, A.upper(), "GPU-"+A.upper(), A.encode(), UUID(A)):
            with self.subTest(value=value):
                self.assertEqual(normalize_gpu_uuid(value), "GPU-"+A)
        self.assertEqual(normalize_gpu_uuid(B), "GPU-"+B)

    def test_missing_malformed_and_mig_rejected(self):
        for value in (None, "", "GPU-", "GPU-A", "0", 0, False, object(), b"\xff",
                      A.replace("-", ""), A[:-1], A+"0", " "+A, A+"\n", A.replace("f", "g"),
                      "MIG-"+A, "MIG-GPU-"+A+"/1/0", "GPU-GPU-"+A, "gpu-"+A):
            with self.subTest(value=value), self.assertRaises(ValidationError): normalize_gpu_uuid(value)

    def test_match_keeps_cuda_order_and_rejects_duplicates_or_mismatch(self):
        self.assertEqual(match_cuda_uuids([B,A], ["GPU-"+A,"GPU-"+B]),
                         (["GPU-"+B,"GPU-"+A],["GPU-"+A,"GPU-"+B]))
        for cuda,nvml in (([],[A]),([A],[]),(None,[A]),([A],None),
                          ([A,"GPU-"+A],[A]),([A],[A,"GPU-"+A.upper()]),([A],[B]),
                          ([None],[A]),([A],["MIG-"+A])):
            with self.subTest(cuda=cuda,nvml=nvml), self.assertRaises(ValidationError): match_cuda_uuids(cuda,nvml)

    def test_monitor_ordinal_table_normalized_without_index_guessing(self):
        inventory=[{"uuid":"GPU-"+A,"index":7},{"uuid":"GPU-"+B,"index":2}]
        self.assertEqual(resolve_gpu(0,None,inventory,cuda_ordinal_uuids=[B,A])["index"],2)
        self.assertEqual(resolve_gpu(0,"1,0",inventory,cuda_ordinal_uuids=[B,A])["index"],7)
        with self.assertRaises(ValidationError): resolve_gpu(0,"0",inventory)
        with self.assertRaises(ValidationError): resolve_gpu(0,None,inventory,cuda_ordinal_uuids=[A,A])
        with self.assertRaises(ValidationError): resolve_gpu(0,None,inventory[:1],cuda_ordinal_uuids=[B])

    def test_smoke_probe_normalizes_checks_inventory_and_closes_nvml(self):
        tensor=Mock()
        operator=Mock(return_value=SimpleNamespace(item=lambda:3))
        torch=SimpleNamespace(tensor=lambda *a:tensor,cuda=SimpleNamespace(is_available=lambda:True,
            device_count=lambda:2,get_device_properties=lambda i:SimpleNamespace(uuid=[B,A][i])))
        nvml=SimpleNamespace(nvmlInit=Mock(),nvmlShutdown=Mock(),nvmlDeviceGetCount=lambda:2,
                             nvmlDeviceGetHandleByIndex=lambda i:i,
                             nvmlDeviceGetUUID=lambda i:("GPU-"+[A,B][i]).encode())
        modules={"torch":torch,"torch_geometric":SimpleNamespace(),
                 "torch_geometric.nn":SimpleNamespace(global_add_pool=operator),
                 "torch_scatter":SimpleNamespace(scatter_add=operator),"pynvml":nvml}
        with patch.dict("sys.modules",modules),patch("experiments.kaggle_smoke.md.version",return_value="DI"):
            result=probe()
            self.assertEqual(result["cuda_logical_uuids"],["GPU-"+B,"GPU-"+A])
            self.assertEqual(result["nvml_uuids"],["GPU-"+A,"GPU-"+B])
            nvml.nvmlShutdown.assert_called_once()
            nvml.nvmlShutdown.reset_mock()
            nvml.nvmlDeviceGetCount=lambda:1
            with self.assertRaisesRegex(ValidationError,"mismatch"): probe()
            nvml.nvmlShutdown.assert_called_once()

    def test_smoke_probe_converts_pytorch_cuuuid_objects_without_relaxing_normalizer(self):
        class FakeCUuuid:
            def __init__(self, text): self.text = text
            def __str__(self): return self.text

        with self.assertRaises(ValidationError): normalize_gpu_uuid(FakeCUuuid(A))
        tensor = Mock()
        operator = Mock(return_value=SimpleNamespace(item=lambda: 3))
        props = [SimpleNamespace(uuid=FakeCUuuid(B)), SimpleNamespace(uuid=FakeCUuuid(A))]
        torch = SimpleNamespace(tensor=lambda *a: tensor, cuda=SimpleNamespace(is_available=lambda: True,
            device_count=lambda: len(props), get_device_properties=lambda i: props[i]))
        nvml = SimpleNamespace(nvmlInit=Mock(), nvmlShutdown=Mock(), nvmlDeviceGetCount=lambda: 2,
                               nvmlDeviceGetHandleByIndex=lambda i: i,
                               nvmlDeviceGetUUID=lambda i: ("GPU-" + [A, B][i]).encode())
        modules = {"torch": torch, "torch_geometric": SimpleNamespace(),
                   "torch_geometric.nn": SimpleNamespace(global_add_pool=operator),
                   "torch_scatter": SimpleNamespace(scatter_add=operator), "pynvml": nvml}
        with patch.dict("sys.modules", modules), patch("experiments.kaggle_smoke.md.version", return_value="DI"):
            result = probe()
            self.assertEqual(result["cuda_logical_uuids"], ["GPU-" + B, "GPU-" + A])
            self.assertEqual(result["nvml_uuids"], ["GPU-" + A, "GPU-" + B])
            nvml.nvmlShutdown.assert_called_once()
            for bad_props in ([SimpleNamespace(uuid=None), SimpleNamespace(uuid=FakeCUuuid(A))],
                              [SimpleNamespace(), SimpleNamespace(uuid=FakeCUuuid(A))],
                              [SimpleNamespace(uuid=FakeCUuuid("bad-uuid")), SimpleNamespace(uuid=FakeCUuuid(A))],
                              [SimpleNamespace(uuid=FakeCUuuid("MIG-" + B)), SimpleNamespace(uuid=FakeCUuuid(A))],
                              [SimpleNamespace(uuid=FakeCUuuid(A)), SimpleNamespace(uuid=FakeCUuuid("GPU-" + A))]):
                nvml.nvmlShutdown.reset_mock()
                props[:] = bad_props
                with self.subTest(bad_props=bad_props), self.assertRaises(ValidationError): probe()
                nvml.nvmlShutdown.assert_called_once()


if __name__ == "__main__": unittest.main()
