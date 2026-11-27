# Phase 2 — Experiment Orchestrator, Configuration và Mock Execution

Ngày hoàn thành: 2026-11-25 (Asia/Bangkok).

## 1. Tóm tắt triển khai

Đã triển khai cấu hình được validate, lịch cố định 30 RunSpec tuần tự, planned argv đúng plan, source verification, subprocess lifecycle, MOCK worker, state/failure/resume và tích hợp Result Manager. Đã cập nhật JSONL partial sau mỗi run theo BRIEF 2.1, vẫn chặn báo cáo chính thức khi chưa đủ 30 success.

**Real execution bị khóa ở CLI trước cả bước load config.** Không có train worker thật, không train/eval test/dựng cache/tải dữ liệu, không cài dependency hoặc sử dụng GPU. Các subprocess thực thi trong tests là fake worker standard-library và collector trong temp.

Đã đọc implementation thật của Result Manager/tests Phase 1, main.py và collector, đối chiếu BRIEF, CLAUDE, plan, báo cáo phân tích, báo cáo Phase 1 và RESULT_SCHEMA. Không dựa riêng vào báo cáo 41 tests của Phase 1.

## 2. File tạo/sửa

Tạo mới:

1. `experiments/experiment_config.example.json` — template, giá trị khoa học chưa chốt để null.
2. `experiments/config.py` — strict configuration parser/validator.
3. `experiments/run_experiments.py` — scheduler, dry-run, Git audit, lifecycle, mock orchestration/CLI.
4. `experiments/mock_worker.py` — module bổ sung nhỏ, subprocess stdlib độc lập để kiểm boundary thực mà không import training code.
5. `experiments/README.md` — hướng dẫn cấu hình, CLI, lifecycle/state/resume và giới hạn.
6. `tests/test_experiment_runner.py` — 43 tests mới.
7. `PHASE2_REPORT.md` — báo cáo này.

Sửa ba file Phase 1:

- `experiments/result_manager.py`: publish partial snapshot, phân biệt snapshot_path/report_path; explicit replace_void cho retry failure có archive.
- `experiments/RESULT_SCHEMA.md`: cập nhật semantics partial JSONL và void retry.
- `tests/test_result_manager.py`: cập nhật hai expectation partial; giữ toàn bộ 41 test methods và chạy lại.

Không sửa `src/`, `main.py`, `plan.md`, `CLAUDE.md`, `results/collect.py`, `.gitignore`, requirements. Báo cáo Phase 1 giữ như lịch sử; semantics mới được ghi trong schema và báo cáo này. Không commit/stage.

## 3. Kiến trúc orchestrator

`config → schedule → dry-run hoặc mock → lifecycle → payload validation → ResultManager → collector adapter → progress`.

- Schedule đúng `base_seed00, bigru_seed00, …, base_seed14, bigru_seed14`, không chạy song song.
- Planned CLI dùng sys.executable và argv list, không shell string. Đây là specification tham chiếu; **không execute main.py**.
- Mock dùng worker riêng với request/result files, environment trước Python startup, CUDA_VISIBLE_DEVICES rỗng.
- stdout/stderr ghi trực tiếp file log, không dùng PIPE có nguy cơ đầy buffer.
- Mỗi attempt có UUID, state/log/request/result riêng; JSON state và canonical results ghi atomic.
- Source verifier dùng Git chỉ đọc, kiểm pinned SHA tồn tại, ghim→HEAD, HEAD→working tree/index và untracked source, kể cả ignored source.
- Workspace MOCK bắt buộc ngoài repository và không phải ancestor; reject link escape. Paths results/state/artifacts thật trong config không được sử dụng cho mock.
- Có DI boundary `executor`, `source_verifier`, `resume_validator` cho tests và tích hợp phase sau. Không có real execution override.

## 4. Configuration schema

| Nhóm | Quy tắc |
|---|---|
| Plan cố định | source SHA aa0689ab…, seeds đúng 0..14, branches base/bigru, radius18, k7, sequential |
| Runtime specification | device integer≥0, PYTHONHASHSEED=0, OMP=4, MKL=4, expected CPU threads2 |
| Expected model | base 4758039, bigru 5725239 |
| Khoa học chưa chốt | n_antigens, train_hash, patch_hash, split_fp, cache_hash, actual FP theo seed, versions, paths, evaluation_policy để null trong example |
| Operational | timeout_sec hữu hạn dương; retry_void boolean |

Unknown fields, sai type/range/plan, duplicate JSON keys, NaN/Infinity bị từ chối. N configurable, không default 250. Path tương đối tính từ config parent directory; example repository `..` trỏ repo root. Actual FP map có thể chưa đủ trong dry/mock và được liệt kê unresolved từng seed.

Mock tạo **synthetic profile riêng** trong MOCK_MANIFEST, không sửa scientific config hoặc khẳng định hash/fingerprint/cache đã được xác minh. N chưa chốt dùng fixture 3 antigen; AUPRC=0.25, duration/peaks=0 chỉ là MOCK. Version labels `MOCK-no-torch`, `MOCK-no-pyg`, `MOCK-no-esm`; checkpoint là text, predictions là MOCK rỗng. Những giá trị này không phải output thực nghiệm.

## 5. API public

| API | Mục đích |
|---|---|
| `load_config`, `ExperimentConfig.from_mapping` | Parse/validate cấu hình |
| `config.path`, `config.unresolved` | Resolve paths và liệt kê giá trị chưa chốt |
| `schedule(config)` | 30 RunSpec, identity/seed/branch/device/expected params |
| `planned_argv(spec)` | Lệnh train tham chiếu, không execute |
| `dry_run(config)` | Dict 30 specs/environment/blockers, không side effects |
| `verify_source(repo, sha)` | Git audit chỉ đọc, không sửa/checkout source |
| `execute_process(...)` | Subprocess log/timeout/interrupt cleanup boundary |
| `run_mock(...)` | Orchestration tuần tự, state/resume/retry explicit |
| `validate_mock_artifacts` | Mock-only provenance hook; Phase 3 thay bằng guard thật |
| `main(argv)` | CLI; real locked, dry/mock allowed |

Result Manager giữ API Phase 1 và thêm `CollectionResult.snapshot_path`; `report_path` chỉ dành cho complete. `save_void(..., replace_void=True)` archive void cũ trước khi thay void mới, chỉ khi caller chọn retry.

## 6. Cách chạy dry-run và mock

Từ repository root:

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode dry-run

$mockWorkspace = Join-Path ([System.IO.Path]::GetTempPath()) 'RoBep-MOCK-demo'
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode mock --mock-workspace "$mockWorkspace" --max-runs 2
```

Chạy lại cùng workspace để resume; bỏ max-runs để hoàn tất lịch MOCK. max-runs chỉ giới hạn số attempts trong phiên, không thêm/bớt seeds khỏi plan. Bỏ workspace sẽ tạo thư mục temp mới, in path và giữ lại để kiểm tra/resume.

Failure simulation: `--mock-run base_seed00 --mock-behavior failure`; các behavior khác gồm timeout, missing, invalid_json, wrong_params, wrong_fingerprint, interrupt, train_complete. Muốn retry void: `--retry-void`, mặc định không retry tự động. Dùng workspace mới nếu muốn thử lại một run đã success mà không đụng evidence cũ.

Real CLI trả exit2: `REAL MODE LOCKED: Phase 3 worker/runtime guards are not implemented.` Không có cờ bỏ qua.

## 7. Ví dụ output dry-run

Trích cấu trúc output, `<sys.executable>` thay đổi theo interpreter máy:

```json
{
  "mode": "dry-run",
  "executable": false,
  "source_verification": "not run in dry-run",
  "runs": [
    {
      "branch": "base", "seed": 0, "device_id": 0,
      "expected_n_params": 4758039, "identity": "base_seed00",
      "argv": ["<sys.executable>", "-u", "main.py", "--mode", "train", "--val", "--k_list", "7", "--radii", "18", "--seed", "0", "--device_id", "0"],
      "environment": {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    }
  ]
}
```

Output đầy đủ có 30 entries, unresolved fields và blockers: worker/guards chưa có, monitoring/provenance chưa có, main.py trực tiếp đặt thread12 và tự eval test, evaluation policy chưa được chốt. Dry-run không gọi subprocess, không tạo Trainer hoặc load data. Tests đã kiểm CLI output và cấm subprocess bằng mocks.

## 8. Resume/failure/lifecycle

- Success chỉ được công nhận nếu exit0 **và** payload schema/identity/params/fingerprint/profile đúng, mock artifacts có đủ. Không đọc metric bằng log regex.
- Nonzero/timeout/interrupt/missing/corrupt payload → void có lý do, log/attempt state lưu riêng, collect sau run, dừng phiên ở lỗi đầu tiên.
- Resume dùng scan(); skip success hợp lệ sau hook kiểm artifact. Record hỏng/conflicting chặn phiên và bảo toàn file, không bị skip hoặc ghi đè.
- Void yêu cầu retry explicit. Failure lần retry lưu thêm attempt; canonical void cũ được archive. Không retry dựa AUPRC.
- Running state còn sót được ghi interrupted/void và bảo toàn attempt; cần retry explicit. Config/manifest/state identity sai bị từ chối, tránh nhầm attempt hoặc đường dẫn.
- `train_complete` là trạng thái riêng, không metric success và không được tính vào đủ 30; không tự gọi eval hoặc chọn policy test. Phase 2 không hỗ trợ resume giữa epoch.
- Config hash khóa khoa học và paths; retry_void/timeout là operational được phép đổi. Profile/source HEAD/runner version đổi làm dừng resume.
- Timeout/KeyboardInterrupt kill/reap subprocess. POSIX process groups; Windows taskkill /T /F với fallback kill parent nếu lệnh cleanup không chạy được. Không tuyên bố production process-tree containment hoàn chỉnh như Windows Job Objects.
- Orchestrator và Result Manager có lock riêng; hard kill có thể để stale lock, phải xác minh tiến trình cũ đã chết trước phục hồi thủ công.

## 9. Điều chỉnh JSONL từ Phase 1

Theo BRIEF 2.1, sau mỗi run adapter publish atomic `runs.jsonl` từ valid success snapshot, kể cả chưa đủ 30. Không publish nếu invalid/conflicts/output lệch. Snapshot rỗng được publish khi chưa có success và không có dữ liệu lỗi.

- `incomplete`: chưa có success; snapshot rỗng.
- `partial`: có success, chưa đủ 30, snapshot_path có giá trị nhưng report_path=None.
- `complete`: đủ chính xác 30 consistent successes; report_path có giá trị.
- `data_error` / `collector_error`: không publish snapshot lỗi.

Collector vẫn chạy nguyên script qua subprocess/staging. Exit1 vì thiếu cặp không hủy success. Exit0 chỉ có một cặp vẫn partial. `require_report()` vẫn kiểm đủ 30 và chống stale/tampered output. Điều chỉnh này thay hành vi “chỉ publish đủ30” của Phase 1; các kiểm tra strict khác giữ nguyên.

## 10. Kết quả tests

Đã chạy thực tế local Windows, Python 3.11.0, không cài dependency:

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Lần chạy cuối: **84 tests trong 99,013 giây, exit0, OK; 84 PASS / 0 FAIL / 0 ERROR**.

| Suite | Số test | Kết quả |
|---|---:|---|
| Phase 1 ResultManagerTests, đã cập nhật partial expectations | 41 | PASS toàn bộ |
| Phase 2 ExperimentRunnerTests | 37 | PASS toàn bộ |
| Phase 2 SourceVerificationTests, repo Git giả | 6 | PASS toàn bộ |

Bao phủ toàn bộ 24 yêu cầu tests Phase 2: đúng30/thứ tự/flags/env/configN/invalid config; dry no execution/real locked; success/failure/timeout/missing/invalid/wrong params; resume/corrupt/void retry; partial snapshot/report rejection; đủ30 mock; staged/unstaged source; mock isolation; interruption/resume. Bổ sung wrong FP, repeated retry failure, large log không PIPE deadlock, train_complete tách biệt, stale running, corrupt state, tampered manifest, parent KeyboardInterrupt cleanup và source untracked bị ignore/committed drift/unknown SHA.

Test full30 thực sự spawn 30 mock workers và dùng collector qua subprocess, sau đó resume không chạy lại success. Source tests dùng Git repo tạm, không sửa repo chính thức. Tests dùng TemporaryDirectory và dọn artifacts. Đây là kết quả kiểm phần mềm, không phải số liệu thí nghiệm mô hình hoặc benchmark tài nguyên.

## 11. Checklist đối chiếu BRIEF

- [x] Schema/result management Phase 1 được tái sử dụng.
- [x] Lịch cố định 15 seed×2 nhánh, tuần tự.
- [x] Planned flags/env đúng; chỉ bigru có use_region_gru.
- [x] Số antigen configurable, unknown science values để null.
- [x] Snapshot JSONL sau mỗi run, void/history/conflict rõ ràng.
- [x] Bảo toàn evidence khi failure/retry và resume success hợp lệ.
- [x] Dry/mock hoạt động không dùng dataset/model/GPU.
- [x] Source verification đọc cả staged/unstaged/untracked.
- [x] Real mode khóa, không lách qua main.py.
- [ ] Bảy runtime guards đầy đủ và model params/fingerprint thật — Phase 3.
- [ ] Monitor RAM/VRAM thật, persistence và vận hành Kaggle — Phase 4.
- [ ] Bàn giao chạy30 thật sau khi science manifests/policy/guards được xác nhận.

## 12. Phần dành cho Phase 3 và Phase 4

Phase 3: worker thật, thread2 sau imports, loader/model/cache guards, actual FP theo seed, checkpoint integrity, artifact provenance trước skip, chốt gate test evaluation và tích hợp trạng thái train_complete→final success đúng policy.

Phase 4: monitor actual RAM/VRAM, timestamp/duration boundaries, timeout/cleanup robust cho runtime GPU, lock/persistence giữa phiên Kaggle, resource/disk budgeting và end-to-end acceptance. Không tự mở khóa real execution chỉ vì dry/mock đã PASS.

## 13. Blocker trước real execution

N/train_hash, patch_hash provenance, cache/data manifest/hash, actual FP theo seed, environment/library versions, test evaluation policy, prediction artifacts cho bootstrap, metrics/resource measurement definitions, retry policy và output persistence vẫn cần xác nhận. Null/unresolved không được biến thành thông số thực nghiệm bằng synthetic profile MOCK.

Chưa có runtime worker hoặc bảy guards đầy đủ; monitor chưa triển khai; nguồn đã ghim vẫn có thread12 và test calls tự động. CLI real vì thế luôn bị khóa, không phụ thuộc số field null còn lại.

## 14. Xác nhận source và giới hạn thay đổi

Source verifier chạy thật trên repo hiện tại đã PASS:

- Source ghim: `aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3`.
- HEAD: `611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb`.
- Không diff source ghim→HEAD hoặc HEAD→working tree/index; không untracked source dưới src/main.py.

Kiểm git diff/status cuối, không sửa src/main.py/plan/CLAUDE/collector hoặc .gitignore. Các file Phase 1/2 đang bị pattern `*` ignore nên Git status có thể rỗng dù tooling đã được tạo/sửa; đã kiểm file tồn tại riêng. Không stage/commit, không ghi MOCK vào results thật, không cài dependency hoặc dùng GPU. Dừng ở Phase 2.
