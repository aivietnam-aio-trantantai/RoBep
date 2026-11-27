"""Allowlisted tooling archive; never include datasets, runtime evidence or credentials."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from .result_manager import _encode
from .preflight import require, sha256_file

MODULES = ("__init__", "config", "result_manager", "run_experiments", "mock_worker", "preflight", "worker",
           "artifact_validator", "monitor", "finalizer", "fixtures", "pipeline", "production", "kaggle_smoke", "package_handoff")
TESTS = ("result_manager", "experiment_runner", "preflight", "worker", "monitor", "finalizer", "pipeline", "production", "gpu_uuid", "smoke_monitor")
FILES = (tuple(f"experiments/{name}.py" for name in MODULES) +
         tuple(f"tests/test_{name}.py" for name in TESTS) +
         ("experiments/README.md", "experiments/RESULT_SCHEMA.md", "experiments/experiment_config.example.json",
          "experiments/production_config.template.json", "experiments/production_manifest.template.json",
          "experiments/production_handoff.template.json", "EXPERIMENT_RUNNER_ANALYSIS.md", "HANDOFF.md", "KAGGLE_SMOKE.md") +
         tuple(f"PHASE{phase}_REPORT.md" for phase in ("1","2","3","4","5","6A")) + ("PHASE6B_UUID_FIX_REPORT.md", "PHASE6B_SMOKE_FIX_REPORT.md"))


def build(repository, destination):
    root, destination = Path(repository).resolve(), Path(destination).resolve()
    inventory = {}
    for name in FILES:
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root), f"missing/unsafe handoff file: {name}")
        inventory[name] = sha256_file(path)
    require(destination.suffix == ".zip" and destination != root, "ZIP destination required")
    require(destination.as_posix() not in {str(root / n) for n in FILES}, "archive would overwrite input")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.tmp")
    require(not temporary.exists(), "previous packaging temporary exists; inspect it")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES: archive.write(root / name, name)
        archive.writestr("TOOLING_INVENTORY.json", _encode({"kind":"TOOLING_HANDOFF", "files":inventory}))
    with zipfile.ZipFile(temporary) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == set(FILES) | {"TOOLING_INVENTORY.json"}, "ZIP inventory mismatch")
        for name, expected in inventory.items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == expected == sha256_file(root/name), f"archive/input changed: {name}")
    temporary.replace(destination)
    checksum = sha256_file(destination)
    destination.with_suffix(".zip.sha256").write_text(f"{checksum}  {destination.name}\n", encoding="utf-8")
    return {"path":str(destination), "sha256":checksum, "files":len(FILES)+1, "inventory":inventory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="RoBep_Experiment_Tooling.zip")
    args = parser.parse_args()
    result = build(Path(__file__).resolve().parents[1], args.output)
    print(_encode(result).decode("utf-8"))


if __name__ == "__main__": main()
