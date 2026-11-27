# Phase 5 — End-to-end Integration và Acceptance Testing

Ngày: 2026-11-26, Asia/Bangkok. Phạm vi: automation Experiment Runner theo BRIEF;
mọi scientific inputs/weights/predictions trong acceptance đều là MOCK.

## 1. Tóm tắt công việc

**ĐÃ TRIỂN KHAI:** pipeline hai phase, scheduler30, source audit, parent preflight,
worker subprocess với bảy guards, monitor, global checkpoint barrier, simulated final
eval subprocess, finalizer, ResultManager, collector, resume/retry và verified local restore.

**ĐÃ KIỂM THỬ MOCK:** luồng đủ30 run, per-run canonical JSON/JSONL, failure injection,
giữ evidence cũ, validate success trước skip, resume train_complete và chuyển workspace.
Production planning/service contract được kiểm bằng dependency injection và giữ hard lock.

**ĐÃ KIỂM THỬ RUNTIME THẬT:** stdlib Python subprocess lifecycle, filesystem/Git audit,
collector chạy thật trên records MOCK. Không phải runtime RoBep/GPU. CPU smoke psutil
trong Phase4 là bằng chứng lịch sử riêng, không chạy lại hoặc đổi thành evidence mô hình.

**CHƯA XÁC MINH:** Trainer/PyTorch/PyG/data/cache/GPU/NVML thật, Kaggle persistence,
approved scientific manifests/policies, và production worker/eval/finalizer trust boundaries.
Đây là bản acceptance tooling, không phải bản phát hành được phép train thật.

## 2. Gap analysis trước tích hợp

Bảng này được xác định từ implementation thực tế trước khi sửa code:

| Thành phần | Trước Phase5 | Giải pháp / phần còn lại |
|---|---|---|
| Phase2 run_mock | Đủ30 specs nhưng success fixture ghi trực tiếp | Giữ regression; thêm run_e2e dùng worker/monitor/finalizer |
| launch_fixture_worker | Một worker + optional monitor, không scheduler chung | Pipeline gọi cho mỗi attempt, giữ identity/resources/logs |
| run_worker | Bảy guards, train_complete và checkpoint lock | Dùng nguyên core; thêm embedded fixture source layout cô lập |
| Final eval fixture | Interface evaluator riêng, chưa chạy toàn lịch | Subprocess riêng sau global barrier30 checkpoints |
| Finalizer | Strict fixture entry, chưa nối vào full loop | Validate persisted evidence, save_success và collect từng run |
| Resume | Phase2 dùng lightweight mock artifact callback | E2E revalidate seal/schema/provenance/full finalizer trước skip |
| Restore | Absolute paths; chưa có chuyển phiên | Verified copy, archive JSON gốc, rebase paths/hash dependencies |
| Production | CLI/adapter/request/evaluator/finalizer locks | Read-only readiness/service plan + independent Phase5 lock; chưa production runtime |

Không suy ra từ báo cáo rằng các API đã tạo thành pipeline; đã đối chiếu và nối các call
thực tế. Không sao chép schema/collector/guards/resource/finalization validation sang engine mới.

## 3. File tạo/sửa

Tạo:

- `experiments/pipeline.py`: E2E orchestration, state/seals, restore, production planning, CLI.
- `experiments/fixtures.py`: reusable isolated fake data/model/loader/HDF5/NVML/RAM adapters và simulated evaluator.
- `tests/test_pipeline.py`: chín acceptance tests với nhiều fault subcases có mục đích.
- `PHASE5_REPORT.md`: báo cáo này.

Sửa:

- `experiments/worker.py`, `experiments/run_experiments.py`: cho embedded fixture source
  đúng `workspace/MOCK_source`, vẫn ngoài repo thật; không nới real execution.
- `experiments/config.py`: cho phép biểu diễn declaration approved-production resource
  policy để kiểm readiness; declaration không có quyền mở khóa và không thay scientific config.
- `experiments/README.md`: CLI, progress/resume/restore, contracts, exact handoff inventory.

Không đổi implementation của seven guards, monitor/finalizer/storage/collector và tests
Phase1–4. Không sửa source khoa học, main.py, plan.md, CLAUDE.md hoặc .gitignore.

## 4. Kiến trúc pipeline cuối

`pipeline.run_e2e` tái sử dụng schedule/verify_source/execute_process/launch_fixture_worker
Phase2; `worker.run_worker` Phase3; `ResourceMonitor` và `finalize_fixture` Phase4;
ResultManager và legacy collector từ Phase1/2.

Fixture adapter tách khỏi RoBepAdapter. Module fixtures chỉ dùng stdlib, không import
test modules để chạy, không import torch/bce/psutil/NVML và không truy cập GPU. Source
argparse được lấy bằng AST function riêng; không import/execute main.py top-level.

Original scientific config được lưu nguyên trong MOCK_pipeline.json. Synthetic profile
riêng có relative paths, mock hashes/manifests/versions/policies. Khi N chưa chốt, fixture
dùng6 synthetic proteins; khi N có giá trị thì dùng N đó, yêu cầu ít nhất2 để có train/val.
Đây không phải quyết định N scientific. Cache fixtures là JSON nhỏ gắn MOCK với tên file
theo protocol, không phải dựng HDF5 cache dự án.

Mỗi run có UUID attempt; mỗi eval/retry eval có folder UUID riêng. Canonical record vẫn
artifact_kind=MOCK_PHASE4 đúng contract finalizer; pipeline/state là MOCK_E2E. Không có
record MOCK trong results/runs chính thức.

## 5. Luồng end-to-end

1. Load/validate config, verify pinned source SHA và tooling/config provenance.
2. Kiểm workspace isolation/seal, state và toàn bộ existing successes trước execution.
3. Lập lịch đúng seeds0..14 × base/bigru theo schedule hiện có.
4. Tạo attempt/state; chạy parent preflight và lưu evidence.
5. Spawn worker bằng sys.executable, fixed environment, CUDA_VISIBLE_DEVICES rỗng.
6. Worker chạy lại preflight, import fake source adapter, parse args/seed, tạo một Trainer
   giả, chạy đầy đủ bảy guards, fake train trong deferred-test gate.
7. ResourceMonitor bind đúng child PID và phase; RSS/VRAM backends giả, duration/lifecycle
   của subprocess thực. Không dùng record success đơn giản của Phase2.
8. Validate train_complete, checkpoint/lock, train resource evidence; giữ pending.
9. Sau khi đủ30 checkpoints, revalidate toàn bộ và ghi all_checkpoints_locked event.
10. Mới bắt đầu final eval subprocess; lựa chọn checkpoint/AUPRC và predictions MOCK
    đi qua artifact validator. Evaluation policy chỉ approved-fixture.
11. Monitor final_eval process; finalizer kiểm identity/provenance/all guards/resources/
    checkpoint/eval/predictions, ResultManager lưu một canonical JSON.
12. Collector cập nhật runs.jsonl ngay sau mỗi success; kiểm progress và tiếp tục.
13. Cuối cùng require_report kiểm đúng30 consistent successes, ghi clean-session seal.

Không lấy validation metric thay final-test metric. Global barrier cũng áp dụng khi
resume hoặc retry: không bỏ checkpoint hỏng để tiếp tục chấm các run khác.

## 6. Cách chạy full mock

Từ repo root, chọn workspace mới ngoài repo:

```powershell
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-E2E-Phase5" --mode mock
```

Dry-run vẫn dùng Phase2:

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode dry-run
```

Progress: `--mode progress --workspace ...`. Resume bằng cùng config/workspace; thêm
`--max-steps N` để giới hạn process attempts trong phiên, không đổi30 specs. Mỗi train
hoặc eval attempt là một step; full successful execution cần hai process phases mỗi run.

Retry void: `--retry-void`. Failed train tạo attempt mới; failed eval giữ selected
checkpoint và tạo eval folder mới. Quyền thay thế void của attempt đã được explicit retry
được lưu qua session boundary; không cần train lại hoặc xin quyền lần nữa để hoàn tất
attempt đó. Một failure mới vẫn dừng và yêu cầu retry explicit ở phiên tiếp theo.

Restore:

```powershell
python -B -m experiments.pipeline --mode restore --restore-from "$env:TEMP\RoBep-E2E-Phase5" --workspace "$env:TEMP\RoBep-E2E-Restored"
```

Destination phải trống. Chi tiết đọc evidence/JSON/logs và mọi CLI trong experiments/README.md.

## 7. Kết quả30 run MOCK — chỉ trạng thái phần mềm

Acceptance kiểm đúng15 seed ×2 branch, đủ30 guarded training completions/checkpoint locks,
barrier trước eval, đủ30 finalizations, đúng30 canonical JSON và30 dòng JSONL cuối.
Collector counts sau success tăng lần lượt1..30. Baseline/BiGRU cùng seed khớp actual FP;
hai seed khác nhau có thể khác FP. Resume đủ30 success có steps=0, skipped=30.

Mỗi canonical record kiểm completion với bảy guard PASS, resource attempt/PID, final eval
split/k/checkpoint identity và metric không bị lấy từ validation fixture. Không báo cáo
hoặc diễn giải giá trị AUPRC giả như bằng chứng khoa học.

Acceptance chạy train và eval qua subprocess thật. File weights/cache/predictions là giả;
không gọi Trainer hoặc evaluator của dự án trên dữ liệu thật.

## 8. Regression và integration tests

Lượt acceptance riêng đã chạy thật: **9 PASS /0 FAIL/ERROR/SKIP**, 689,316 giây. Sau đó
bổ sung assertion về retry authorization qua session và fingerprint mismatch thực sự
(giữ train/val disjoint), rồi chạy toàn bộ suite trên code cuối:

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Kết quả cuối ngày 2026-11-26: **226 PASS / 0 FAIL / 0 ERROR / 0 SKIP**,
`Ran 226 tests in 605.478s`, `OK`, process exit code 0. Suite gồm 217 regression
tests Phase 1–4 và 9 integration tests Phase 5; không tăng số test bằng các assertions
hình thức. Các fault cases được gộp bằng subTest theo hành vi pipeline.

Lượt thử ban đầu phát hiện preflight evidence file bị glob nhầm thành run state; đã
tách parent preflight sang preflight/ và chạy lại acceptance. Không tính lượt thử bị
dừng để sửa lỗi là PASS. Đo thời gian tests là kiểm phần mềm local, không phải runtime
benchmark mô hình hoặc ngân sách thí nghiệm.

## 9. Failure/resume/restore acceptance

| Nhóm | Đã kiểm MOCK |
|---|---|
| Guards/preflight | Dataset guard FAIL, preflight UNVERIFIED, invalid cache, params sai, actual FP sai |
| Process | Exit nonzero, timeout, KeyboardInterrupt của worker; monitor evidence được giữ |
| Checkpoint | Missing checkpoint, hash mismatch; chặn train completion/barrier |
| Evaluation | Missing/incomplete predictions, validation split giả mạo final eval bị từ chối |
| Resource/finalizer | Monitor failure, missing VRAM field, wrong attempt khiến finalizer từ chối |
| Collector | Collector lỗi sau success; canonical success được giữ và phiên sau collect lại |
| Tampering | Sửa checkpoint/state hoặc xóa resource evidence; resume và restore fail closed |
| Retry | Không có explicit retry thì retry_required; retry bảo toàn attempts/files cũ |
| Session | Dừng sau một số train, copy/restore và tiếp tục phần còn lại; không train lại train_complete |
| Success resume | Revalidate finalizer và hashes trước skip; không đổi canonical JSON tại cùng workspace |

Restore dùng hai temporary workspaces. Kiểm file hashes trước và sau copy, archive JSON
gốc rồi rebase absolute artifact paths. Config dùng relative paths nên config digest
không đổi. Dependent hashes/resource bundle và collector snapshot được tính lại có
restore_audit. Test restore successes còn đổi tên workspace cũ để chứng minh resume
không phụ thuộc đường dẫn cũ; vẫn skip30 mà không chạy lại success.

Giới hạn: seal là integrity manifest trong trusted workspace, không phải digital signature.
Hard-kill parent có thể để stale lock/unsealed files. Trường hợp đó bị chặn, giữ nguyên
evidence để kiểm thủ công; không tự sửa seal, xóa lock hoặc tuyên bố crash recovery tự
động đầy đủ. Progress command kiểm clean-session seal, không phải live monitoring UI.
Không hỗ trợ resume giữa epoch. Không tuyên bố local restore là persistence Kaggle thật.

## 10. Trạng thái production wiring

**ĐÃ TRIỂN KHAI:** production_plan với contract cho approved configuration/source/
dataset-cache/environment/runtime hooks/evaluation/resource policy/runtime acceptance;
đối chiếu config digest/source SHA và actual source audit. Lazy services gồm adapter,
executor, monitor, source/checkpoint/resource validators và ResultManager. Tests inject
spies: source audit được gọi, adapter/executor/monitor không được khởi động.

approved-fixture không đáp ứng production requirements. Declaration approved-production
trong config không tự xác nhận approval. Ngay cả checklist có cấu trúc đầy đủ cũng trả
executable=False; run_production ném PHASE5_REAL_LOCKED. Không có đường gọi main.py trực
tiếp để né worker guards. Đây là validation/wiring plan, không phải xác thực chữ ký duyệt.

**CÁC KHÓA VẪN CÒN:** real CLI Phase2; real CLI/run_production Phase5; RoBepAdapter.import_source;
worker.validate_request chỉ nhận fixture scope; final_evaluation chỉ fixture; finalize_fixture
chỉ fixture records và workspace ngoài repo. Legacy canonical_success helper cũng khóa.

**CHƯA TRIỂN KHAI PRODUCTION EXECUTION BOUNDARY:** trusted approval loader, request entry
cho RoBepAdapter, production eval subprocess và production finalizer entry/artifact routing.
Không sao chép logic validation thành một bản production giả. Phase6 phải nối các boundary
này vào các validators/state/executor đã có sau khi policy/runtime evidence thực sự được
duyệt; không thay thế bằng fixture markers hoặc bỏ checks để gọi trực tiếp main.py.

Luồng fixture vẫn gọi rõ các fake factories; chuyển production cần thay input/adapter/
eval/finalizer boundary, không viết lại scheduler, ResultManager, collector, checkpoint/
prediction/resource validation hoặc retry/state semantics. Không tuyên bố production path
đã sẵn sàng chạy thật chỉ vì mock acceptance PASS.

## 11. Checklist theo nhiệm vụ BRIEF

| Yêu cầu automation | Trạng thái |
|---|---|
| Config N và đúng15 seeds×2 branches | ĐÃ TRIỂN KHAI, KIỂM THỬ MOCK; N scientific vẫn unresolved |
| Lệnh/env thống nhất theo plan | Planned argv + AST parser + child env, regression PASS |
| Bảy kiểm tra bắt buộc trước train | Worker hiện có được gọi trong E2E, all-pass evidence/failure injection |
| Load-only/source/params/threads/FP | Tái sử dụng guards, không sửa scientific source |
| RAM/VRAM/time | Monitor được nối từng phase; resources giả, duration/process lifecycle thực |
| Record/void/log/evidence, JSONL sau từng success | Finalizer/ResultManager/collector tích hợp và kiểm end-to-end |
| Resume/retry, báo mọi planned seed | Đúng schedule, success validated trước skip, void explicit retry |
| Test dùng ở bước cuối, đúng checkpoint/metric | Global30-checkpoint barrier và final eval artifacts; chưa test thật |
| Bàn giao để trưởng nhóm chạy | File inventory/CLI/contracts/blockers; chưa authorize real |
| Không đổi thiết kế hoặc lấy metric log đo cũ | Giữ nguyên plan/source; không có scientific result mới |

## 12. Danh sách file bàn giao

Clone repo đúng nhánh trước, verify SHA ghim, rồi chuyển đủ các file sau; pattern `*`
trong .gitignore khiến git status không liệt kê tooling. Không tự sửa .gitignore/commit.

```text
experiments/__init__.py
experiments/config.py
experiments/experiment_config.example.json
experiments/result_manager.py
experiments/run_experiments.py
experiments/mock_worker.py
experiments/preflight.py
experiments/worker.py
experiments/artifact_validator.py
experiments/monitor.py
experiments/finalizer.py
experiments/fixtures.py
experiments/pipeline.py
experiments/README.md
experiments/RESULT_SCHEMA.md
tests/test_result_manager.py
tests/test_experiment_runner.py
tests/test_preflight.py
tests/test_worker.py
tests/test_monitor.py
tests/test_finalizer.py
tests/test_pipeline.py
EXPERIMENT_RUNNER_ANALYSIS.md
PHASE1_REPORT.md
PHASE2_REPORT.md
PHASE3_REPORT.md
PHASE4_REPORT.md
PHASE5_REPORT.md
```

Cần có nguyên source/Git metadata, main.py, prepare_run.py, results/collect.py và các
BRIEF/CLAUDE/plan từ checkout gốc. Không ship synthetic workspace như official dataset.
Production manifests/approvals phải được trưởng nhóm cung cấp riêng sau khi duyệt.

## 13. Blocker thực sự còn lại

- Official N/subset/train/test/cache provenance/hash/labels, patch_hash derivation,
  actual validation FP theo seed và exact environment/library versions chưa xác nhận.
- Runtime hooks (thread2/load-only/batch probe/deferred test), evaluation timing,
  resource/duration/GPU mapping policies chưa approved cho run thật.
- Chưa kiểm HDF5/PyTorch/PyG/RoBepAdapter/NVML thật; chưa kiểm actual data split cùng
  seed giữa hai tiến trình hoặc semantics evaluator fallback/skip trên dữ liệu thật.
- Production trust boundaries/artifact routing chưa nối vào executable entry vì thiếu
  approved manifests/runtime acceptance. Các hard locks không được coi là đã gỡ.
- Kaggle disk/mount/persistence/restore/process cleanup/hard interruption chưa kiểm thật.

Không cần thêm storage service, dashboard, experiment tracking platform hoặc thay đổi
thống kê/model để giải quyết nhiệm vụ được giao.

## 14. Các bước chính xác Phase6 trên Kaggle

1. Clone/verify pinned source, chuyển đủ tooling inventory; chạy regression và E2E MOCK
   trong workspace riêng để kiểm môi trường stdlib/filesystem trước data dự án.
2. Nhận official approved config/manifests/policies; ghi approval provenance và digest.
   Không copy MOCK_config/approval markers thành production profile.
3. Verify exact Python/torch/PyG/esm/bce origin, source and real HDF5/cache/train/test
   hashes/membership/stamps bằng preflight chỉ đọc. Không tự sửa/dựng cache để vượt guard.
4. Kiểm actual CUDA→NVML UUID/PID mapping và monitor bằng workload nhỏ được phép; kiểm
   unavailable/permissions/cleanup/overhead. Chốt duration definition và sampling policy.
5. Sau khi được phép kiểm runtime không train, audit actual loader/FP hai process seed0,
   counts/threads/model branch/params và RNG-preserving batch probe; đối chiếu approved manifest.
6. Chốt output routing/attempt isolation và expected eval inputs; ghim best AUPRC checkpoint,
   exact state keys/shapes, label/prediction coverage và evaluator fallback behavior.
7. Implement trusted production request/eval/finalizer boundary bằng các interfaces đã
   có, tách domain fixture/production; không copy validation hay mở hard lock bằng boolean
   trong config. Re-run dependency-injection tests và runtime acceptance đã được duyệt.
8. Kiểm lưu/restore thật giữa hai Kaggle sessions, checksum state/log/checkpoint/resource/
   result; xác minh stale-lock/unclean interruption recovery và không mất success đã có.
9. Trưởng nhóm xác nhận đủ scientific/runtime approvals và phạm vi chạy trước khi một
   thay đổi riêng mở real execution. Phase5 không thực hiện bước mở khóa hoặc train/eval thật.

Không chạy test set thật để chọn policy, checkpoint, k hoặc ngưỡng; final-eval schedule
phải tuân thủ policy cuối đã duyệt. Không suy từ fixtures rằng runtime acceptance đã xong.

## 15. Xác nhận source và Git

verify_source('.') đã PASS repo thật với source
aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3 và HEAD
611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb. git diff --exit-code HEAD -- src/ main.py
plan.md CLAUDE.md results/collect.py .gitignore không có thay đổi.

Đã kiểm git check-ignore -v và file inventory riêng; git status rỗng không có nghĩa
tooling không tồn tại. Không stage/commit, không sửa .gitignore, không tạo MOCK records
trong results/runs chính thức. Dừng sau Phase5, không triển khai Phase6 hoặc mở real execution.
