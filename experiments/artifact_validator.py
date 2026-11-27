"""Strict checkpoint/prediction boundaries, independent of torch and sklearn."""
from pathlib import Path
import math

from .preflight import require, sha256_file
from .result_manager import ValidationError, _atomic_write, _encode, _loads


def safe_path(workspace, path, *, must_exist=True):
    root = Path(workspace).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    require(path.resolve().is_relative_to(root) and path.resolve() != root,
            "artifact escapes workspace")
    cursor = path
    while cursor != root and cursor != cursor.parent:
        require(not cursor.is_symlink(), "artifact symlink forbidden")
        cursor = cursor.parent
    if must_exist:
        require(path.is_file(), "artifact missing")
    return path.resolve()


def validate_checkpoint(workspace, path, expected_hash, model, provenance, expected_provenance,
                        *, reader):
    path = safe_path(workspace, path)
    require(path.name == "best_auprc_model.bin", "only best AUPRC checkpoint allowed")
    digest = sha256_file(path)
    require(digest == expected_hash, "checkpoint hash mismatch")
    require(provenance == expected_provenance and
            {"seed", "branch", "configuration_hash", "source_sha"} <= set(provenance),
            "checkpoint provenance mismatch")
    data = reader(path)  # Runtime: torch.load(map_location='cpu', weights_only=True), no fallback.
    require(data.get("model_class") == "RoBep", "checkpoint model class mismatch")
    require(data.get("config") == model.get_config(), "checkpoint config mismatch")
    require(data["config"].get("use_region_gru") is (provenance["branch"] == "bigru"),
            "checkpoint branch mismatch")
    actual, expected = data.get("model_state"), model.state_dict()
    require(isinstance(actual, dict) and set(actual) == set(expected), "checkpoint keys mismatch")
    for key, tensor in actual.items():
        require(tuple(tensor.shape) == tuple(expected[key].shape), f"checkpoint shape mismatch: {key}")
    require(sha256_file(path) == digest, "checkpoint changed during inspection")
    return {"path": str(path), "sha256": digest, "provenance": provenance,
            "keys": sorted(actual), "config": data["config"]}


def pooled_ap(labels, scores):
    """Average precision with score ties, matching non-interpolated sklearn AP."""
    positives = sum(labels)
    require(positives > 0, "pooled labels have no positives")
    ordered = sorted(zip(scores, labels), reverse=True)
    tp = seen = 0
    area = 0.0
    i = 0
    while i < len(ordered):
        score = ordered[i][0]
        added = 0
        while i < len(ordered) and ordered[i][0] == score:
            added += ordered[i][1]
            seen += 1
            i += 1
        tp += added
        area += (added / positives) * (tp / seen)
    return area


def as_evaluator_float(value, ten="auprc"):
    """sklearn tra numpy.float64 chu khong phai float.

    Do duoc 27/11/2026 tren may 24gb, sklearn 1.6.1:
    type(average_precision_score(...)) is numpy.float64. Vi vay phep kiem
    type(x) in (float, int) o duoi se tu choi MOI run that neu khong ep kieu.

    numpy.float64 va float cua Python deu la IEEE-754 binary64, nen ep kieu
    la KHONG mat chu so nao. Chi nhan float, int va numpy.float64; moi kieu
    khac -- ke ca numpy.float32, chi khoang 7 chu so thap phan, khong du cho
    phep so rel_tol=1e-12 o cuoi ham nay -- van bi tu choi.

    Kiem bang TEN kieu chu khong import numpy, de giu dung cau dau file:
    module nay doc lap voi torch va sklearn.

    value is None duoc tra nguyen de phep require ben duoi van bao dung
    thong diep cu "invalid pooled AUPRC" khi thieu metric.
    """
    if value is None or type(value) in (float, int):
        return value
    t = type(value)
    require(t.__module__ == "numpy" and t.__name__ == "float64",
            f"{ten}: kieu {t.__module__}.{t.__name__} khong duoc chap nhan")
    return float(value)


def validate_predictions(result, expected_ids, *, expected_labels=None):
    require(isinstance(result, dict), "missing evaluator result")
    metric = as_evaluator_float(result.get("probability_metrics", {}).get("auprc"))
    require(type(metric) in (float, int) and math.isfinite(metric) and 0 <= metric <= 1,
            "invalid pooled AUPRC")
    proteins = result.get("protein_results")
    require(isinstance(proteins, list) and proteins, "missing protein predictions")
    seen, labels, scores, normalized = set(), [], [], []
    for protein in proteins:
        from .preflight import protein_ids
        identity = protein_ids([[protein.get("pdb_id"), protein.get("chain_id")]])[0]
        require(identity not in seen, "duplicate protein prediction")
        seen.add(identity)
        y, p = protein.get("true_epitopes"), protein.get("predicted_probabilities")
        require(isinstance(y, list) and isinstance(p, list) and len(y) == len(p) > 0,
                "missing/misaligned label and probability arrays")
        require(type(protein.get("num_residues")) is int and protein["num_residues"] == len(y),
                "residue count mismatch")
        require(all(type(v) is int and v in (0, 1) for v in y), "labels must be binary integers")
        require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in p),
                "invalid probabilities")
        if expected_labels is not None:
            require(expected_labels.get(identity) == y, "bootstrap labels differ between runs")
        labels.extend(y)
        scores.extend(p)
        normalized.append({"protein_id": identity, "true_epitopes": y,
                           "predicted_probabilities": p})
    require(seen == set(expected_ids) and len(seen) == len(expected_ids), "test protein coverage mismatch")
    require(math.isclose(metric, pooled_ap(labels, scores), rel_tol=1e-12, abs_tol=1e-12),
            "pooled AUPRC differs from full-precision predictions")
    return {"auprc": metric, "proteins": normalized, "precision": "unrounded evaluator values"}


def lock_checkpoint(workspace, checkpoint, lock_path):
    """Immutable selection sidecar, not an OS-level immutable file; rehash before/after eval."""
    path = safe_path(workspace, lock_path, must_exist=False)
    require(not path.exists(), "checkpoint selection already locked")
    _atomic_write(path, _encode(checkpoint))
    return path


def final_evaluation(*, fixture_only, policy, workspace, checkpoint, lock_path, evaluator, expected_ids,
                     expected_labels=None):
    # Independent lock: a policy flag alone can never enable project evaluation in Phase 3.
    require(fixture_only is True and getattr(evaluator, "fixture_only", False) is True,
            "REAL EVALUATION LOCKED in Phase 3")
    require(policy == "approved-fixture-final-eval", "final evaluation policy unresolved")
    selection = safe_path(workspace, lock_path)
    require(_loads(selection.read_text(encoding="utf-8")) == checkpoint,
            "checkpoint selection lock mismatch")
    path = safe_path(workspace, checkpoint["path"])
    require(path.name == "best_auprc_model.bin" and sha256_file(path) == checkpoint["sha256"],
            "locked checkpoint changed")
    result = evaluator(model_path=path, radius=18.0, k=7, split="test")
    require(sha256_file(path) == checkpoint["sha256"], "checkpoint changed during final eval")
    return validate_predictions(result, expected_ids, expected_labels=expected_labels)


def canonical_success(*args, **kwargs):
    raise ValidationError("canonical success locked: Phase 4 monitor and Phase 5 acceptance required")
