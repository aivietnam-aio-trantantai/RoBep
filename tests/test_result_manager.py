"""All fixtures are MOCK and isolated in TemporaryDirectory."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.result_manager import (
    ConflictError, ResultManager, ValidationError, run_filename, validate_run,
)


COLLECTOR = Path(__file__).resolve().parents[1] / "results" / "collect.py"


def mock_record(branch="base", seed=0, **updates):
    record = dict(
        commit_sha="a" * 40, seed=seed, branch=branch, auprc=0.25,
        split_fp="b" * 12, train_hash="c" * 12, patch_hash="d" * 12,
        n_params=4758039 if branch == "base" else 5725239,
        python_version="3.13.16", n_antigens=321, duration_sec=12.5,
        ran_parallel=False, gpu_name="MOCK GPU", timestamp="2026-11-25T12:00:00+07:00",
        status="success", val_split_fp=f"{seed:012x}", peak_ram_mib=12.0,
        peak_vram_mib=3.0, cpu_threads=2, torch_version="MOCK",
        torch_geometric_version="MOCK", esm_version="MOCK",
        checkpoint_path="MOCK/checkpoint.bin", checkpoint_hash="e" * 64,
        protein_predictions_path="MOCK/proteins.json", log_path="MOCK/run.log",
        repo_head="f" * 40, runner_hash="a" * 64,
    )
    record.update(updates)
    return record


class ResultManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="robep-mock-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "results"
        self.manager = ResultManager(self.root)

    def write_raw(self, name, value):
        self.manager.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.manager.runs_dir / name
        path.write_text(value, encoding="utf-8")
        return path

    def full_set(self):
        for seed in range(15):
            for branch in ("base", "bigru"):
                self.manager.save_success(mock_record(branch, seed))

    def test_valid_baseline(self):
        self.assertEqual(validate_run(mock_record())["n_params"], 4758039)

    def test_valid_bigru(self):
        self.assertEqual(validate_run(mock_record("bigru"))["n_params"], 5725239)

    def test_wrong_bigru_params(self):
        with self.assertRaises(ValidationError):
            validate_run(mock_record("bigru", n_params=4758039))

    def test_all_required_fields(self):
        for key in mock_record():
            with self.subTest(field=key):
                record = mock_record()
                del record[key]
                with self.assertRaises(ValidationError):
                    validate_run(record)

    def test_auprc_range(self):
        for value in (-0.1, 1.01):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_run(mock_record(auprc=value))
        for value in (0, 1):
            validate_run(mock_record(auprc=value))

    def test_auprc_nonfinite(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_run(mock_record(auprc=value))

    def test_seed_range(self):
        for seed in (-1, 15):
            with self.subTest(seed=seed), self.assertRaises(ValidationError):
                validate_run(mock_record(seed=seed))

    def test_seed_types(self):
        for seed in (True, False, "0", 0.0, None):
            with self.subTest(seed=seed), self.assertRaises(ValidationError):
                validate_run(mock_record(seed=0) | {"seed": seed})

    def test_branch(self):
        for branch in ("gru", None, [], True):
            with self.subTest(branch=branch), self.assertRaises(ValidationError):
                validate_run(mock_record() | {"branch": branch})

    def test_filename_mismatch(self):
        self.write_raw("bigru_seed00.json", json.dumps(mock_record()))
        state = self.manager.scan()
        self.assertIn("bigru_seed00.json", state.invalid_files)
        self.assertFalse(state.completed)

    def test_void(self):
        self.manager.save_void("base", 0, "MOCK interruption")
        state = self.manager.scan()
        self.assertIn(("base", 0), state.voided)
        self.assertIn(("base", 0), state.pending)
        self.assertFalse(state.complete)
        validate_run({"status": "void", "void_reason": "MOCK"}, filename="base_seed01.json")
        with self.assertRaises(ValidationError):
            validate_run({"status": "void", "void_reason": "MOCK", "auprc": 0})

    def test_corrupt_json(self):
        self.write_raw("base_seed00.json", '{"seed":')
        self.assertTrue(self.manager.scan().invalid_files)

    def test_duplicate(self):
        self.manager.save_success(mock_record())
        self.write_raw("copy.json", json.dumps(mock_record()))
        state = self.manager.scan()
        self.assertTrue(state.conflicts)
        self.assertNotIn(("base", 0), state.completed)

    def test_idempotent_save(self):
        path = self.manager.save_success(mock_record())
        old = path.read_bytes()
        self.assertEqual(self.manager.save_success(mock_record()), path)
        self.assertEqual(path.read_bytes(), old)
        self.assertFalse((self.root / "history").exists())

    def test_overwrite_conflict(self):
        path = self.manager.save_success(mock_record())
        old = path.read_bytes()
        with self.assertRaises(ConflictError):
            self.manager.save_success(mock_record(auprc=0.3))
        with self.assertRaises(ConflictError):
            self.manager.save_void("base", 0, "MOCK failed retry")
        self.assertEqual(path.read_bytes(), old)

    def test_one_pair_not_complete(self):
        for branch in ("base", "bigru"):
            self.manager.save_success(mock_record(branch))
        self.assertFalse(self.manager.scan().complete)
        self.assertEqual(len(self.manager.scan().pending), 28)

    def test_exactly_30(self):
        self.full_set()
        self.assertTrue(self.manager.scan().complete)
        self.assertEqual(self.manager.scan().pending, [])

    def test_actual_split_mismatch_same_seed(self):
        self.manager.save_success(mock_record())
        self.manager.save_success(mock_record("bigru", val_split_fp="1" * 12))
        self.assertTrue(self.manager.scan().conflicts)
        self.assertFalse(self.manager.scan().completed)

    def test_actual_split_different_seeds_allowed(self):
        for seed in (0, 1):
            for branch in ("base", "bigru"):
                self.manager.save_success(mock_record(branch, seed))
        self.assertEqual(len(self.manager.scan().completed), 4)
        self.assertFalse(self.manager.scan().has_errors)

    def test_configurable_antigens(self):
        for n in (1, 250, 450, 574):
            with self.subTest(n=n):
                validate_run(mock_record(n_antigens=n), expected={"n_antigens": n})

    def test_resume_only_valid(self):
        self.manager.save_success(mock_record())
        self.manager.save_void("bigru", 0, "MOCK error")
        self.write_raw("base_seed01.json", "[]")
        state = self.manager.scan()
        self.assertEqual(set(state.completed), {("base", 0)})
        self.assertEqual(len(state.pending), 29)

    def test_collector_exit_one_partial_pair(self):
        self.manager.save_success(mock_record())
        result = self.manager.collect(COLLECTOR)
        self.assertEqual((result.state, result.returncode), ("partial", 1))
        self.assertIsNone(result.report_path)
        self.assertEqual(len(result.snapshot_path.read_text().splitlines()), 1)
        self.assertIn(("base", 0), self.manager.scan().completed)

    def test_collector_exit_zero_partial_pairs(self):
        for branch in ("base", "bigru"):
            self.manager.save_success(mock_record(branch))
        result = self.manager.collect(COLLECTOR)
        self.assertEqual((result.state, result.returncode), ("partial", 0))
        with self.assertRaises(ValidationError):
            self.manager.require_report()

    def test_collector_complete_and_stale_report(self):
        self.full_set()
        result = self.manager.collect(COLLECTOR)
        self.assertEqual((result.state, result.returncode), ("complete", 0))
        self.assertEqual(self.manager.require_report(), result.report_path)
        result.report_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(ValidationError):
            self.manager.require_report()

    def test_collector_invalid_blocks_and_revokes(self):
        self.full_set()
        self.manager.collect(COLLECTOR)
        self.write_raw("base_seed00.json", "not JSON")
        result = self.manager.collect(COLLECTOR)
        self.assertEqual(result.state, "data_error")
        self.assertFalse((self.root / "runs.jsonl").exists())
        self.assertTrue(list((self.root / "history").glob("*.archive")))

    def test_retry_void_preserves_evidence(self):
        path = self.manager.save_void("base", 0, "MOCK OOM")
        before = path.read_bytes()
        with self.assertRaises(ConflictError):
            self.manager.save_success(mock_record())
        self.manager.save_success(mock_record(), replace_void=True)
        archive = list((self.root / "history").glob("*.archive"))
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive[0].read_bytes(), before)
        self.assertIn(("base", 0), self.manager.scan().completed)

    def test_invariant_conflict(self):
        for field, changed in (("split_fp", "f" * 12), ("n_antigens", 450),
                               ("python_version", "3.13.14")):
            with self.subTest(field=field):
                root = self.root / field
                manager = ResultManager(root)
                manager.save_success(mock_record())
                manager.save_success(mock_record("bigru", **{field: changed}))
                self.assertTrue(manager.scan().conflicts)
                self.assertFalse(manager.scan().completed)

    def test_expected_manifest_and_seed_fingerprint(self):
        manager = ResultManager(self.root, expected={"train_hash": "e" * 12})
        with self.assertRaises(ValidationError):
            manager.save_success(mock_record())
        manager = ResultManager(self.root, expected_val_splits={0: "e" * 12})
        with self.assertRaises(ValidationError):
            manager.save_success(mock_record())

    def test_hash_formats(self):
        for name in ("commit_sha", "repo_head", "split_fp", "val_split_fp",
                     "train_hash", "patch_hash", "checkpoint_hash", "runner_hash"):
            for value in ("xyz", "A" * len(mock_record()[name]), None):
                with self.subTest(field=name, value=value), self.assertRaises(ValidationError):
                    validate_run(mock_record(**{name: value}))

    def test_resources_and_types(self):
        bad = {"n_antigens": [0, -1, True, 1.5], "n_params": [4758039.0, True],
               "duration_sec": [-1, True, float("nan")], "ran_parallel": [0, "false"],
               "peak_ram_mib": [-1, None, float("inf")],
               "peak_vram_mib": [-1, True], "cpu_threads": [12, 2.0, True]}
        for name, values in bad.items():
            for value in values:
                with self.subTest(field=name, value=value), self.assertRaises(ValidationError):
                    validate_run(mock_record(**{name: value}))

    def test_timestamp(self):
        for value in ("yesterday", "2026-11-25", "2026-11-25T12:00:00",
                      "2026-02-30T12:00:00+07:00"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_run(mock_record(timestamp=value))
        validate_run(mock_record(timestamp="2026-11-25T05:00:00Z"))

    def test_atomic_failure_preserves_old_void(self):
        path = self.manager.save_void("base", 0, "MOCK interruption")
        original = path.read_bytes()
        with patch("experiments.result_manager.os.replace", side_effect=OSError("MOCK disk failure")):
            with self.assertRaises(OSError):
                self.manager.save_success(mock_record(), replace_void=True)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(list(self.root.rglob("*.tmp")))
        self.assertFalse((self.root / ".result_manager.lock").exists())

    def test_duplicate_json_keys_and_nonfinite_extra(self):
        self.write_raw("base_seed00.json", '{"status":"void","status":"void","void_reason":"x"}')
        self.assertTrue(self.manager.scan().has_errors)
        with self.assertRaises(ValidationError):
            validate_run(mock_record(extra={"value": float("nan")}))

    def test_corrupt_existing_is_preserved(self):
        path = self.write_raw("base_seed00.json", "broken")
        with self.assertRaises(ConflictError):
            self.manager.save_success(mock_record())
        self.assertEqual(path.read_text(), "broken")

    def test_lock_conflict(self):
        self.root.mkdir(parents=True)
        (self.root / ".result_manager.lock").write_text("MOCK")
        with self.assertRaises(ConflictError):
            self.manager.save_success(mock_record())

    def test_collector_failure(self):
        self.manager.save_success(mock_record())
        result = self.manager.collect(self.root / "missing.py")
        self.assertEqual(result.state, "collector_error")
        self.assertIsNone(result.report_path)

    def test_void_only_and_empty_incomplete(self):
        self.assertEqual(self.manager.collect(COLLECTOR).state, "incomplete")
        self.manager.save_void("base", 0, "MOCK")
        self.assertEqual(self.manager.collect(COLLECTOR).state, "incomplete")

    def test_extra_31st_file_blocks_completion(self):
        self.full_set()
        self.write_raw("extra.json", json.dumps(mock_record()))
        self.assertFalse(self.manager.scan().complete)
        self.assertEqual(self.manager.collect(COLLECTOR).state, "data_error")

    def test_canonical_replace_failure_keeps_archive_and_original(self):
        path = self.manager.save_void("base", 0, "MOCK original")
        before = path.read_bytes()
        real_replace = os.replace

        def fail_canonical(source, destination):
            if Path(destination) == path:
                raise OSError("MOCK canonical rename failure")
            return real_replace(source, destination)

        with patch("experiments.result_manager.os.replace", side_effect=fail_canonical):
            with self.assertRaises(OSError):
                self.manager.save_success(mock_record(), replace_void=True)
        self.assertEqual(path.read_bytes(), before)
        archives = list((self.root / "history").glob("*.archive"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0].read_bytes(), before)
        self.assertFalse(list(self.root.rglob("*.tmp")))

    def test_unexpected_collector_exit_and_output(self):
        self.manager.save_success(mock_record())
        fake = Path(self.temporary.name) / "MOCK_collector.py"
        fake.write_text("raise SystemExit(2)\n", encoding="utf-8")
        result = self.manager.collect(fake)
        self.assertEqual((result.state, result.returncode), ("collector_error", 2))
        fake.write_text("from pathlib import Path\n"
                        "Path(__file__).with_name('runs.jsonl').write_text('{}\\n')\n",
                        encoding="utf-8")
        result = self.manager.collect(fake)
        self.assertEqual(result.state, "collector_error")
        self.assertIsNone(result.report_path)

    def test_nonobject_save(self):
        with self.assertRaises(ValidationError):
            self.manager.save_success([])


if __name__ == "__main__":
    unittest.main()
