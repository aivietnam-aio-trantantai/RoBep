"""Read-only preflight. No project/deep-learning imports at module import time."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .config import ENVIRONMENT
from .result_manager import ValidationError, _encode, _loads


class Unverified(ValidationError):
    """Missing approval or evidence, never equivalent to PASS."""


def require(condition, message, observed=None):
    if not condition:
        error = ValidationError(message)
        error.observed = observed
        raise error


def approved(value, label):
    if value is None:
        raise Unverified(f"unresolved: {label}")
    return value


def evidence(name, expected, operation):
    row = dict(name=name, status="UNVERIFIED", expected=expected, observed=None,
               evidence=None, failure_reason=None)
    try:
        row["observed"] = operation()
        row["evidence"] = row["observed"]
        row["status"] = "PASS"
    except Unverified as exc:
        row["failure_reason"] = str(exc)
    except Exception as exc:
        row["status"] = "FAIL"
        row["observed"] = getattr(exc, "observed", None)
        row["evidence"] = row["observed"]
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
    return row


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train_hash(pairs):
    # EXACT prepare_run.py: preserve list order, default separators/ensure_ascii.
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:12]


def fingerprint(ids):
    return hashlib.sha256("|".join(sorted(set(ids))).encode()).hexdigest()[:12]


def protein_ids(pairs):
    require(isinstance(pairs, list) and bool(pairs), "split must be nonempty list")
    require(all(isinstance(p, list) and len(p) == 2 and
                all(isinstance(s, str) and s and not any(c in s for c in "_|/\\")
                    for s in p) for p in pairs), "antigens must be [pdb_id, chain_id] strings")
    ids = [f"{p}_{c}" for p, c in pairs]
    require(len(ids) == len(set(ids)), "duplicate antigen")
    return ids


def validate_splits(path, config, manifest):
    data = _loads(Path(path).read_text(encoding="utf-8"))
    require(isinstance(data, dict) and set(data) == {"train", "test"}, "expected train/test splits only")
    train, test = protein_ids(data["train"]), protein_ids(data["test"])
    require(not set(train) & set(test), "train/test overlap")
    require(len(train) == approved(config["n_antigens"], "n_antigens"), "N train mismatch")
    digest = train_hash(data["train"])
    require(digest == approved(config["train_hash"], "train_hash") ==
            approved(manifest.get("train_hash"), "manifest.train_hash"), "train hash mismatch")
    expected_test = approved(manifest.get("test"), "manifest.test")
    protein_ids(expected_test)
    require(data["test"] == expected_test, "test list differs from approved manifest")
    return {"train": train, "test": test, "train_hash": digest,
            "n_antigens": len(train), "path": str(Path(path).resolve())}


def reference_fingerprint(path):
    # Run exactly the prepare_run.py algorithm in a fresh hashseed=0 interpreter.
    code = ("import json,random,hashlib,sys;"
            "k=[f'{a}_{b}' for a,b in json.load(open(sys.argv[1]))['train']];"
            "l=list(set(k));random.seed(0);random.shuffle(l);"
            "print(hashlib.sha256('|'.join(sorted(l[int(0.8*len(l)):])).encode()).hexdigest()[:12])")
    result = subprocess.run([sys.executable, "-B", "-c", code, str(path)],
                            env={**os.environ, **ENVIRONMENT}, capture_output=True,
                            text=True, check=True, timeout=30)
    return result.stdout.strip()


def validate_environment(config, repository, observed):
    for name in ("python", "torch", "torch_geometric", "esm"):
        require(observed.get(name) == approved(config["versions"][name], name),
                f"{name} version mismatch")
    require(Path(observed["bce_file"]).resolve() ==
            (Path(repository) / "src/bce/__init__.py").resolve(), "bce belongs to another repository")
    require(observed.get("environment") == ENVIRONMENT, "worker environment mismatch")
    return observed


def inspect_environment():
    """Lazy runtime probe; no GPU calls. Not invoked by fixture tests."""
    import importlib.metadata as md
    import importlib.util
    spec = importlib.util.find_spec("bce")
    return {"python": platform.python_version(),
            **{k: md.version(k) for k in ("torch", "torch_geometric", "esm")},
            "bce_file": spec.origin if spec else "",
            "environment": {k: os.environ.get(k) for k in ENVIRONMENT}}


CACHE_FIELDS = {"x", "pos", "rsa", "edge_index", "edge_attr", "y", "y_node",
                "embeddings2", "covered_indices"}
CACHE_ATTRS = {"center_idx", "precision", "pdb_id", "chain_id", "num_nodes"}


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def validate_cache(data_dir, splits, manifest, expected_hash, *, opener=None):
    """Hash bytes in chunks; inspect one HDF5 group's metadata at a time."""
    cache = Path(data_dir) / "region_cache"
    require((cache / ".train_hash").read_text(encoding="utf-8").strip() == splits["train_hash"],
            "cache .train_hash mismatch")
    disk = _loads((cache / "manifest.json").read_text(encoding="utf-8"))
    approved_manifest = approved(manifest, "cache manifest")
    require(disk == approved_manifest, "cache manifest mismatch")
    require(hashlib.sha256(_encode(disk)).hexdigest() == approved(expected_hash, "cache_hash"),
            "cache manifest digest mismatch")
    require(disk.get("train_hash") == splits["train_hash"] and disk.get("radius") == 18,
            "cache train/radius mismatch")
    require(isinstance(disk.get("provenance"), dict) and bool(disk["provenance"]),
            "cache provenance missing")
    require(set(disk.get("files", {})) == {"train", "test"}, "cache files manifest incomplete")
    if opener is None:
        try:
            import h5py
        except ImportError as exc:
            raise Unverified("h5py unavailable; HDF5 runtime not verified") from exc
        opener = h5py.File
    result = {}
    for split in ("train", "test"):
        path = cache / "sphere_r18" / f"{split}_dataset_complete.h5"
        require(path.resolve().is_relative_to(cache.resolve()), "cache path escapes root")
        entry = disk["files"][split]
        require(path.is_file(), f"missing {split} cache")
        digest = sha256_file(path)
        require(digest == entry.get("sha256"), f"{split} cache content hash mismatch")
        with opener(path, "r") as hf:
            n = hf.attrs["num_samples"]
            require(not isinstance(n, bool) and int(n) == n and n > 0, "invalid num_samples")
            n = int(n)
            require(n == entry.get("num_samples"), "num_samples manifest mismatch")
            require(hf.attrs["radius"] == 18 and _decode(hf.attrs["data_split"]) == split,
                    "HDF5 radius/split mismatch")
            require(bool(hf.attrs["complete_dataset"]), "incomplete HDF5")
            require(len(hf) == n, "HDF5 graph count mismatch")
            members = set()
            for i in range(n):
                group = hf[f"graph_{i}"]
                require(CACHE_FIELDS <= set(group) and CACHE_ATTRS <= set(group.attrs),
                        f"missing fields in graph_{i}")
                require(int(group.attrs["num_nodes"]) > 0, "empty graph")
                for field in CACHE_FIELDS:
                    require(hasattr(group[field], "shape") and len(group[field].shape) > 0,
                            f"invalid dataset {field}")
                require(group["y"].shape == (1,), "invalid recall shape")
                pair = [[_decode(group.attrs["pdb_id"]), _decode(group.attrs["chain_id"])]]
                members.update(protein_ids(pair))
            expected_members = protein_ids(entry.get("antigens"))
            require(members == set(expected_members), "cache membership differs from manifest")
            require(members <= set(splits[split]), "cache contains foreign split antigen")
            # Approved subset may document antigens with no cached graphs; never invent it.
        result[split] = {"path": str(path.resolve()), "sha256": digest,
                         "num_samples": n, "antigens": sorted(members)}
    return result


def run_preflight(config, manifest, *, source_verifier=None, environment_probe=inspect_environment,
                  cache_opener=None, reference_probe=reference_fingerprint):
    from .run_experiments import verify_source
    source_verifier = source_verifier or verify_source
    values, repo = config.values, config.path("repository")
    data = config.path("data")
    rows = {}
    rows["source"] = evidence("source", values["source_sha"],
                              lambda: source_verifier(repo, values["source_sha"]))
    def paths():
        require(data == (repo / "data").resolve(), "data path differs from pinned BASE_DIR/data")
        require(config.path("cache") == data / "region_cache", "cache path differs from source")
        return str(data)
    rows["paths"] = evidence("paths", "source paths", paths)
    split_path = data / "epitopes/data_splits.json" if data else None
    rows["train_hash"] = evidence("train_hash", values["train_hash"],
        lambda: validate_splits(split_path, values, manifest))
    splits = rows["train_hash"]["observed"]
    def cache_check():
        if splits is None or rows["paths"]["status"] != "PASS":
            raise Unverified("valid splits and source paths required")
        return validate_cache(data, splits, manifest.get("cache"), values["cache_hash"], opener=cache_opener)
    rows["cache"] = evidence("cache", values["cache_hash"], cache_check)
    rows["environment"] = evidence("environment", values["versions"],
        lambda: validate_environment(values, repo, environment_probe()))
    def reference():
        if splits is None:
            raise Unverified("valid splits required")
        value = reference_probe(split_path)
        require(value == approved(values["split_fp"], "split_fp"), "reference split_fp mismatch")
        return value
    rows["reference"] = evidence("reference", values["split_fp"], reference)
    return rows
