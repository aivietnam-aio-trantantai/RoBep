# Phase 1 — Result Schema và Result Manager

Ngày hoàn thành: 2026-11-25, Asia/Bangkok.

## 1. Tóm tắt công việc

Đã triển khai module standard-library để validate, lưu atomic, quản lý void/history/conflict, kiểm tra tiến độ và resume, đối chiếu invariant và actual fingerprint theo seed. Adapter gọi collector hiện có bằng subprocess trong thư mục tạm và chỉ publish JSONL khi đủ đúng 30 success hợp lệ. Không triển khai train worker hay Experiment Runner đầy đủ.

Cơ sở: `BRIEF_Nhat_update.md` phần 2, `CLAUDE.md`, `plan.md`, `EXPERIMENT_RUNNER_ANALYSIS.md`, `results/README.md`, `results/collect.py`. Giữ nguyên source ghim và collector. Mọi thông số chưa chốt nhận từ caller/manifest; không gán giá trị thực nghiệm mặc định.

## 2. File tạo hoặc sửa

Năm file mới, không ghi đè file tương ứng có sẵn:

1. `experiments/__init__.py` — package không có side effect model/training.
2. `experiments/result_manager.py` — validation/storage/progress/collector API.
3. `experiments/RESULT_SCHEMA.md` — schema và quy ước bàn giao người C.
4. `tests/test_result_manager.py` — 41 unittest, fixtures MOCK trong TemporaryDirectory.
5. `PHASE1_REPORT.md` — báo cáo này.

Không sửa `src/`, `main.py`, `plan.md`, `CLAUDE.md`, `results/collect.py`, `results/README.md`, `.gitignore`, requirements hoặc kiến trúc. Không tạo record trong `results/runs/` thật, không tạo `runs.jsonl` thật. Không stage/commit.

## 3. Thiết kế module

- Không import torch/bce, không đọc dữ liệu thật, không cần dependency mới.
- `validate_run` trả bản sao JSON độc lập; chặn missing fields/type/range/nonfinite/hash/timestamp sai. NaN/Infinity trong extra fields cũng bị chặn. Strict reader chặn duplicate JSON object keys.
- Success schema gồm 14 legacy + 14 trường mới bắt buộc. Void là schema riêng, không có metric thay thế.
- Atomic write: file tạm cùng thư mục → flush/fsync → os.replace; POSIX fsync directory. Lock O_EXCL cho cooperative writers.
- Idempotent khi save cùng nội dung. Khác nội dung hoặc file hỏng thì ConflictError. Retry void→success cần `replace_void=True`, archive bytes cũ trước replacement.
- Progress chỉ công nhận success hợp lệ, không conflicted; số antigen configurable. Invariant conflict không tự chọn bản thắng.
- Collector chạy nguyên script trong staging directory: không để collector gốc publish JSONL invalid vào results chính thức.
- `require_report` kiểm lại đầy đủ và so output với canonical records, chặn output stale/tampered.

Giới hạn rõ ràng: đây là kiểm schema/consistency, không chứng minh checkpoint tồn tại, hash artifact đúng, model đã train hay arrays bootstrap đủ. Mọi input MOCK trong tests cũng hợp lệ về cấu trúc; provenance thực phải do Phase 2 cung cấp. Directory lock không ngăn writer ngoài API; stale lock cần kiểm tra thủ công. Atomic write không thay thế backup/persistence của Kaggle.

## 4. API public và cách sử dụng

| API | Kết quả / hành vi |
|---|---|
| `run_filename(branch, seed)` | Tên canonical, validate identity |
| `validate_run(record, filename=None, expected=None)` | Record hợp lệ hoặc ValidationError; expected là manifest caller cung cấp |
| `ResultManager(results_dir, expected=None, expected_val_splits=None)` | Không tạo run khi chỉ khởi tạo |
| `save_success(record, replace_void=False)` | Path; idempotent hoặc ConflictError; explicit void retry có archive |
| `save_void(branch, seed, reason, metadata=None)` | Path; ghi identity/reason, chặn metric/override reserved metadata |
| `scan()` | Progress: completed, voided, pending, invalid_files, conflicts, complete, has_errors |
| `collect(collector_path, timeout=60)` | CollectionResult: state, returncode, stdout, stderr, report_path |
| `require_report()` | Path chỉ khi hiện tại đủ 30 consistent successes và output khớp |

Ví dụ tích hợp tương lai, các biến record/manifest phải do runtime thật cung cấp; đây không phải lệnh chạy thí nghiệm:

```python
manager = ResultManager(results_directory,
                        expected=approved_manifest_fields,
                        expected_val_splits=approved_seed_fingerprints)
state = manager.scan()
if (branch, seed) in state.completed:
    pass  # có thể skip bookkeeping; Phase 2 vẫn cần kiểm artifact provenance
else:
    manager.save_success(measured_record)
outcome = manager.collect(repository / "results/collect.py")
if outcome.state == "complete":
    path_for_analysis = manager.require_report()
```

Nếu `data_error`: xem scan.invalid_files/conflicts. Nếu `collector_error`: xem raw stderr/returncode. `incomplete` không biến record mới thành void. Không dùng raw exit code hay dòng “Du 15 cap” làm quyết định hoàn tất.

## 5. Schema cuối cùng được đề xuất

Chi tiết từng field/kiểu/đơn vị/ví dụ MOCK nằm trong `experiments/RESULT_SCHEMA.md`.

- Giữ 14 fields legacy, bổ sung đầy đủ 14 fields yêu cầu, bắt buộc cho success.
- `status=success`; `status=void` với reason không rỗng cho thất bại; void không chứa auprc.
- `split_fp` là reference seed0, invariant toàn bộ; `val_split_fp` actual từng seed, chỉ đối chiếu cặp cùng seed.
- Hash ngắn 12 lowercase hex; commit/repo_head 40; checkpoint/runner full SHA256 64 đề xuất. Không có thuật toán patch_hash được tự sáng tạo.
- MiB là 2^20 bytes; tài nguyên hữu hạn không âm; cpu_threads integer 2. Không dùng 0 để che dữ liệu chưa đo.
- Timestamp ISO8601 có offset, Python version major.minor.patch; library versions giữ text không rỗng.
- Path tương đối quy ước từ repo root, không được coi là đã xác minh artifact.
- `n_antigens>0`, kiểm equality với manifest khi caller truyền, không hard-code 250.
- `repo_head` không bắt buộc bằng commit_sha; invariants giữ đúng collector. Có thể khóa thêm field bằng expected manifest.

## 6. Kết quả từng nhóm unit test

Đã chạy thật trên Windows local, Python **3.11.0**. Đây là môi trường kiểm standard-library bookkeeping, không xác nhận môi trường train Python 3.13/Kaggle.

Lệnh:

```powershell
python -B -m unittest discover -s tests -p test_result_manager.py -v
```

| Nhóm | Tests (tên bỏ tiền tố test_) | Kết quả |
|---|---|---|
| Valid/schema | valid_baseline, valid_bigru, wrong_bigru_params, all_required_fields, nonobject_save | 5 PASS |
| AUPRC/identity/type | auprc_range, auprc_nonfinite, seed_range, seed_types, branch, filename_mismatch | 6 PASS |
| Hash/resource/time/config | hash_formats, resources_and_types, timestamp, configurable_antigens, expected_manifest_and_seed_fingerprint | 5 PASS |
| Void/corruption/duplicate/conflict | void, corrupt_json, duplicate, idempotent_save, overwrite_conflict, corrupt_existing_is_preserved, duplicate_json_keys_and_nonfinite_extra | 7 PASS |
| Progress/resume/consistency | one_pair_not_complete, exactly_30, actual_split_mismatch_same_seed, actual_split_different_seeds_allowed, resume_only_valid, invariant_conflict, extra_31st_file_blocks_completion | 7 PASS |
| Atomic/history/lock | retry_void_preserves_evidence, atomic_failure_preserves_old_void, canonical_replace_failure_keeps_archive_and_original, lock_conflict | 4 PASS |
| Collector integration | collector_exit_one_partial_pair, collector_exit_zero_partial_pairs, collector_complete_and_stale_report, collector_invalid_blocks_and_revokes, collector_failure, void_only_and_empty_incomplete, unexpected_collector_exit_and_output | 7 PASS |

Các nhóm bao phủ đủ 22 yêu cầu test tối thiểu. Nhiều test có subTest cho missing từng field, invalid nhiều kiểu, giá trị biên, invariants khác nhau; tổng dưới đây đếm test methods, không đếm subTest.

## 7. Tổng số test

**41 PASS / 0 FAIL / 0 ERROR.** Lần chạy cuối: 41 tests trong 4,081 giây, exit code 0, unittest báo OK. Có gọi collector thật trên records MOCK được staging trong temp; fake collector dùng riêng cho failure/output mismatch test. Không chạy collector trên results thật.

## 8. Lỗi phát hiện và cách xử lý

1. Collector gốc có thể exit0 với chỉ một cặp: strict exact-set validation yêu cầu 30 keys và không có extra/invalid files.
2. Exit1 khi thiếu một nhánh là trạng thái tiến độ: adapter phân loại incomplete nếu output khớp validated snapshot, không void success đã ghi.
3. Collector gốc ghi JSONL dù có problem: staging và prevalidation, không publish partial/invalid output.
4. Fingerprint actual khác nhau theo seed: giữ reference trong invariant, kiểm actual theo cặp, không so across seed.
5. Ghi đè có thể mất evidence: explicit conflict, idempotency, archive-before-replace khi retry void.
6. Crash/disk failure khi ghi: tests inject os.replace failure cả trước archive và tại canonical replacement; file cũ nguyên vẹn, archive giữ bằng chứng nếu đã hoàn tất, temp được dọn.
7. Record có NaN/Infinity hoặc duplicate JSON fields: reject sớm, không dùng JSON mặc định permissive của collector để chứng nhận dữ liệu.
8. JSONL cũ hoặc bị sửa: collect thu hồi output cũ có archive; require_report so lại canonical records trước sử dụng.
9. Không có test failure tồn đọng. Kết quả trên là kiểm chứng module Phase 1, không phải kết quả AUPRC hay đo tài nguyên mô hình.

## 9. Quyết định cần xác nhận trước chạy thật

- Chốt ý nghĩa reference split_fp/actual val_split_fp với trưởng nhóm/người C.
- Chốt N, train_hash, expected per-seed fingerprints, exact Python/library versions.
- Cung cấp thuật toán/provenance patch_hash gốc. Format/equality validation không xác minh thuật toán.
- Chốt thuật toán runner_hash (một file hay canonical manifest nhiều file), checkpoint hash bytes, đường dẫn artifact portable.
- Chốt peak RAM/VRAM đo kiểu nào, sampling interval, duration bao gồm những phase nào. Schema success hiện không nhận null resource.
- Chốt prediction artifact JSON/CSV, đủ test IDs/labels/residue alignment để bootstrap.
- Chốt retry policy và persistence giữa phiên; không tự gỡ stale lock hoặc chạy lại seed theo metric.
- Không tự coi toàn bộ các giá trị trên đã duyệt chỉ vì module hỗ trợ chúng.

## 10. Checklist đối chiếu BRIEF_Nhat_update.md

- [x] Sản phẩm A: schema kết quả được ghi rõ, giữ 14 legacy fields, có mở rộng cho tài nguyên/môi trường/artifacts.
- [x] Mỗi run một filename base/bigru_seedNN.json; JSONL là sản phẩm tổng hợp.
- [x] Ghi atomic sau mỗi success; không đợi đủ 30 mới lưu canonical JSON.
- [x] Void có lý do, giữ bằng chứng retry, không dùng AUPRC=0 thay lỗi.
- [x] Phát hiện nhầm model bằng n_params; N configurable.
- [x] Tách fingerprint tham chiếu và actual theo seed.
- [x] Collector được tận dụng qua subprocess, không sửa.
- [x] Mock/tests hoàn toàn ở temp; không đưa metric giả vào runs thật.
- [ ] Bảy preflight runtime trước train: Phase 2, chưa được schema-only validation thay thế.
- [ ] Vòng lặp 30 run, monitor tài nguyên và bàn giao chạy thực: Phase 2.
- [ ] Thông báo/commit để bàn giao người C: chưa thực hiện vì phase này không yêu cầu gửi thông điệp hoặc commit.

## 11. Việc dành cho Phase 2

Triển khai orchestrator/worker, check source ghim, cache/data/membership, thread2 sau imports, model params thật, actual validation fingerprints, monitoring RAM/VRAM, checkpoint integrity, gate eval test, artifact arrays và provenance, subprocess lifecycle, retry/session resume và Kaggle persistence. Khi đó chỉ gọi save_success sau khi runtime evidence đủ; không điền placeholders để vượt schema.

## 12. Xác nhận phạm vi và Git

Kiểm tra git status/diff trước và sau công việc. `src/`, `main.py`, `plan.md`, collector và các tracked files không bị sửa. Repo ignore file mới bằng pattern `*`; năm file Phase 1 tồn tại nhưng có thể không hiện trong git status. Không sửa `.gitignore`, không stage/commit để vượt rule ignore. Không train/eval thật, không tải dataset/cache, không cài dependency. Dừng ở Phase 1 sau khi tests và báo cáo hoàn tất.
