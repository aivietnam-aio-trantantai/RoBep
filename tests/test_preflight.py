"""No HDF5/deep-learning dependency: tiny metadata doubles and temporary files."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from experiments.config import ENVIRONMENT, load_config, ExperimentConfig
from experiments.preflight import (CACHE_ATTRS, CACHE_FIELDS, Unverified, evidence,
    fingerprint, reference_fingerprint, run_preflight, train_hash, validate_cache,
    validate_environment, validate_splits, sha256_file)
from experiments.result_manager import ValidationError, _encode

REPO = Path(__file__).resolve().parents[1]


class FakeH5(dict):
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


class Group(dict):
    pass


def make_h5(pairs, split):
    hf = FakeH5()
    hf.attrs = dict(num_samples=len(pairs), radius=18, data_split=split, complete_dataset=True)
    for i, (pdb, chain) in enumerate(pairs):
        group = Group({name: SimpleNamespace(shape=(1,)) for name in CACHE_FIELDS})
        group.attrs = dict(center_idx=0, precision=1.0, pdb_id=pdb, chain_id=chain, num_nodes=1)
        hf[f"graph_{i}"] = group
    return hf


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.repo = self.root / "fake-repository"
        data = self.repo / "data"
        self.cache = data / "region_cache"
        (self.cache / "sphere_r18").mkdir(parents=True)
        (data / "epitopes").mkdir()
        self.splits = {"train": [["a", "A"], ["b", "B"], ["c", "C"]], "test": [["z", "Z"]]}
        self.split_path = data / "epitopes/data_splits.json"
        self.split_path.write_text(json.dumps(self.splits), encoding="utf-8")
        values = copy.deepcopy(load_config(REPO / "experiments/experiment_config.example.json").values)
        values.update(n_antigens=3, train_hash=train_hash(self.splits["train"]),
                      split_fp="b" * 12, patch_hash="c" * 12, evaluation_policy="deferred",
                      val_split_fp_by_seed={str(i): fingerprint(["c_C"]) for i in range(15)},
                      versions={k: "3.11.0" if k == "python" else "MOCK" for k in values["versions"]})
        values["paths"].update(repository=str(self.repo), data=str(data), cache=str(self.cache))
        self.h5 = {split: make_h5(pairs, split) for split, pairs in self.splits.items()}
        cache_manifest = {"train_hash": values["train_hash"], "radius": 18,
                          "provenance": {"kind": "MOCK", "source": values["source_sha"]}, "files": {}}
        for split, pairs in self.splits.items():
            path = self.cache / "sphere_r18" / f"{split}_dataset_complete.h5"
            path.write_bytes(f"MOCK {split}, not HDF5".encode())
            cache_manifest["files"][split] = {"sha256": sha256_file(path),
                "num_samples": len(pairs), "antigens": pairs}
        (self.cache / ".train_hash").write_text(values["train_hash"], encoding="utf-8")
        (self.cache / "manifest.json").write_bytes(_encode(cache_manifest))
        values["cache_hash"] = hashlib.sha256(_encode(cache_manifest)).hexdigest()
        self.config = ExperimentConfig.from_mapping(values, self.root)
        self.manifest = {"train_hash": values["train_hash"], "test": self.splits["test"], "cache": cache_manifest}
        self.environment = {**values["versions"], "environment": dict(ENVIRONMENT),
                            "bce_file": str(self.repo / "src/bce/__init__.py")}

    def opener(self, path, mode):
        if mode != "r":
            raise AssertionError("cache must be read-only")
        return self.h5[Path(path).name.split("_")[0]]

    def preflight(self, config=None, manifest=None):
        return run_preflight(config or self.config, manifest or self.manifest,
            source_verifier=lambda repo, sha: {"source_sha": sha, "repository": str(repo)},
            environment_probe=lambda: self.environment, cache_opener=self.opener,
            reference_probe=lambda path: "b" * 12)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="robep-phase3-")
        self.addCleanup(temp.cleanup)
        self.f = Fixture(temp.name)

    def splits(self):
        return validate_splits(self.f.split_path, self.f.config.values, self.f.manifest)

    def cache(self):
        return validate_cache(self.f.config.path("data"), self.splits(), self.f.manifest["cache"],
                              self.f.config.values["cache_hash"], opener=self.f.opener)

    def test_all_preflight_pass(self):
        self.assertTrue(all(r["status"] == "PASS" for r in self.f.preflight().values()))

    def test_exact_serialization_and_order(self):
        pairs = self.f.splits["train"]
        self.assertEqual(train_hash(pairs), hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:12])
        self.assertNotEqual(train_hash(pairs), train_hash(list(reversed(pairs))))

    def test_train_hash_mismatch(self):
        self.f.manifest["train_hash"] = "0" * 12
        with self.assertRaisesRegex(ValidationError, "hash mismatch"): self.splits()

    def test_train_test_overlap(self):
        self.f.splits["test"] = self.f.splits["train"][:1]
        self.f.split_path.write_text(json.dumps(self.f.splits))
        with self.assertRaisesRegex(ValidationError, "overlap"): self.splits()

    def test_n_configurable(self):
        self.assertEqual(self.splits()["n_antigens"], 3)
        self.f.config.values["n_antigens"] = 4
        with self.assertRaisesRegex(ValidationError, "N train"): self.splits()

    def test_strict_split_format(self):
        for value in ({"train": [], "test": []}, {"train": [["a", "A"]] * 2, "test": [["z", "Z"]]},
                      {"train": ["a_A"], "test": [["z", "Z"]]}, {"train": [], "val": []}):
            with self.subTest(value=value):
                self.f.split_path.write_text(json.dumps(value))
                with self.assertRaises(ValidationError): self.splits()

    def test_duplicate_json_key(self):
        self.f.split_path.write_text('{"train": [], "train": [], "test": []}')
        with self.assertRaisesRegex(ValidationError, "duplicate"): self.splits()

    def test_test_manifest_mismatch(self):
        self.f.manifest["test"] = [["q", "Q"]]
        with self.assertRaisesRegex(ValidationError, "test list"): self.splits()

    def test_cache_valid_streaming_metadata(self):
        self.assertEqual(self.cache()["train"]["num_samples"], 3)

    def test_cache_missing_not_created(self):
        path = self.f.cache / "sphere_r18/train_dataset_complete.h5"
        path.unlink()
        with self.assertRaises(ValidationError): self.cache()
        self.assertFalse(path.exists())

    def test_cache_corrupted_content(self):
        (self.f.cache / "sphere_r18/train_dataset_complete.h5").write_bytes(b"broken")
        with self.assertRaisesRegex(ValidationError, "content hash"): self.cache()

    def test_cache_stamp_unchanged_on_failure(self):
        path = self.f.cache / ".train_hash"
        path.write_text("bad")
        with self.assertRaises(ValidationError): self.cache()
        self.assertEqual(path.read_text(), "bad")

    def test_cache_manifest_mismatch(self):
        (self.f.cache / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValidationError, "manifest mismatch"): self.cache()

    def test_cache_membership_mismatch(self):
        self.f.h5["train"]["graph_0"].attrs["pdb_id"] = "foreign"
        with self.assertRaisesRegex(ValidationError, "membership"): self.cache()

    def test_cache_metadata_and_required_fields(self):
        for mutation in (lambda h: h.attrs.update(num_samples=0), lambda h: h.pop("graph_2"),
                         lambda h: h["graph_0"].pop("covered_indices"),
                         lambda h: h.attrs.update(radius=20), lambda h: h.attrs.update(data_split="test")):
            self.f.h5["train"] = make_h5(self.f.splits["train"], "train")
            mutation(self.f.h5["train"])
            with self.assertRaises((ValidationError, KeyError)): self.cache()

    def test_python_exact_version(self):
        self.f.environment["python"] = "3.11.1"
        self.assertEqual(self.f.preflight()["environment"]["status"], "FAIL")

    def test_package_versions_and_origin(self):
        for key in ("torch", "torch_geometric", "esm", "bce_file"):
            observed = {**self.f.environment, key: "wrong"}
            with self.assertRaises(ValidationError):
                validate_environment(self.f.config.values, self.f.repo, observed)

    def test_reference_mismatch(self):
        self.f.config.values["split_fp"] = "0" * 12
        self.assertEqual(self.f.preflight()["reference"]["status"], "FAIL")

    def test_reference_subprocess_deterministic(self):
        self.assertEqual(reference_fingerprint(self.f.split_path), reference_fingerprint(self.f.split_path))

    def test_unverified_distinct_from_pass(self):
        self.f.config.values["n_antigens"] = None
        self.assertEqual(self.f.preflight()["train_hash"]["status"], "UNVERIFIED")

    def test_wrong_source_path(self):
        self.f.config.values["paths"]["data"] = str(self.f.root / "elsewhere")
        self.assertEqual(self.f.preflight()["paths"]["status"], "FAIL")

    def test_source_failure_preserved(self):
        row = evidence("source", "pinned", lambda: (_ for _ in ()).throw(ValidationError("dirty")))
        self.assertEqual(row["status"], "FAIL")
        self.assertIn("dirty", row["failure_reason"])
