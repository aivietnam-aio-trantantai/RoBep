# Phase 3 — RoBep worker và bảy runtime guards

Ngày: 2026-11-25, Asia/Bangkok. Phạm vi: implementation và kiểm thử cô lập bằng fixtures.
Không phải báo cáo kết quả thí nghiệm RoBep.

## 1. Tóm tắt triển khai

Đã bổ sung preflight chỉ đọc, worker contract, bảy runtime guards, hooks có policy,
checkpoint/prediction validation và đường subprocess tích hợp với executor/ResultManager
Phase 2. Worker chỉ trả failed hoặc train_complete; không tạo canonical success.

**Real mode vẫn bị khóa độc lập với policy/config.** RoBepAdapter có binding tới source
đã đối chiếu nhưng public entry từ chối import source thật. Các tests chỉ dùng fake
Trainer, model, loaders, HDF5 metadata doubles, checkpoint bytes giả trong temp directory.

Không train thật, không eval test thật, không dùng GPU, không tải/cài dependency, không
dựng cache dữ liệu dự án, không ghi fake run vào results/runs chính thức.

## 2. File tạo/sửa

Tạo:

- `experiments/preflight.py`: strict split/hash, cache, môi trường, reference fingerprint, evidence.
- `experiments/worker.py`: request validation, dormant RoBep adapter, hooks, bảy guards, completion CLI.
- `experiments/artifact_validator.py`: safe paths, checkpoint integrity, selection lock, predictions/AP.
- `tests/test_preflight.py`: fixtures nhỏ và tests preflight.
- `tests/test_worker.py`: fake adapters/Trainer/loaders/model, worker/hook/artifact/integration tests.
- `PHASE3_REPORT.md`: báo cáo này.

Sửa:

- `experiments/run_experiments.py`: cập nhật lý do real lock; thêm launch/record fixture completion.
- `experiments/README.md`: usage, manifest/request/result contract và giới hạn Phase 3.
- `experiments/RESULT_SCHEMA.md`: phân biệt completion với canonical success.

Giữ nguyên ResultManager implementation và toàn bộ tests Phase 1/2, config example,
src/, main.py, plan.md, CLAUDE.md, results/collect.py, .gitignore. Không commit/stage.

## 3. Kiến trúc worker

Parent dùng `launch_fixture_worker()` → executor Phase 2 → `sys.executable -B -m
experiments.worker` → request + fixture module trong workspace tạm → completion JSON atomic.
Environment được đặt trước startup: PYTHONHASHSEED=0, OMP_NUM_THREADS=4,
MKL_NUM_THREADS=4; fixture process có CUDA_VISIBLE_DEVICES rỗng.

Worker kiểm request/policy trước preflight và import. Sau preflight PASS, fake/source
adapter import → set threads2 → parse args theo planned_argv → set_seed → cài load-only
→ Trainer đúng một lần → kiểm guards → recheck threads → train giả trong eval gate.
Sau train, kiểm best AUPRC checkpoint và lưu selection sidecar; trả train_complete.

Source đối chiếu trực tiếp:

- `main.py:11`, `main.py:125`: import Trainer, parse args và `set_seed(args.seed)`.
- `trainer.py:22`: import đặt threads12; `trainer.py:112`: tạo loader; `trainer.py:155`: tạo model.
- `data.py:475`: path cache `BASE_DIR/data/region_cache/sphere_r18`.
- `data.py:489`: chọn load hoặc build/save. `_load_cache` tại `data.py:675` nuốt exception.
- `data.py:775`: load cache có lọc zero_ratio; không dùng thời gian load làm guard.
- `data.py:1243`: actual protein-level split; `data.py:1395`: lấy antigen từ dataset.
- `trainer.py:811`: k-validation có explicit antigens; `trainer.py:334` và `:347`: hai test calls.
- `RoBep.py:401`: checkpoint chứa model_state/config; `RoBep.py:450` trở đi auto-match keys,
  do đó strict=True ở loader gốc không đủ chặn checkpoint thiếu tham số.

Các tên source trên thuộc `src/bce/data/`, `src/bce/utils/`, `src/bce/model/` tương ứng.

## 4. API và request/result contract

`run_preflight(ExperimentConfig, manifest, ...)` trả mapping evidence source/paths/train_hash/
cache/environment/reference. Dependency injection dùng cho source probe, HDF5 opener,
environment và reference probe; không import torch/bce ở module scope.

`run_worker(request, adapter, preflight_runner=...)` trả completion. Request gồm:

| Field | Contract |
|---|---|
| kind, approval_scope | MOCK_PHASE3, fixture-only; không chấp nhận REAL |
| branch, seed | base/bigru, integer 0..14 |
| attempt_id | tên an toàn bắt đầu MOCK_; không slash/path traversal |
| workspace | riêng ngoài repo thật; launcher cũng kiểm links |
| config/config_base | cấu hình Phase 2; fixture phải trỏ fake repository |
| configuration_hash | SHA256 của `_encode(config.values)` |
| manifest | approved-fixture train_hash, exact test list, cache manifest |
| policies | từng hook và train phải opt-in approved-fixture |
| peer | optional: seed/branch/configuration_hash/val_split_fp của nhánh còn lại |

Marker approved-fixture chỉ diễn tả consent cho test, không chứng minh phê duyệt khoa học.
Các giá trị khoa học chưa duyệt trong example vẫn null, không tự điền từ fixture.

Completion chứa identity/config digest, exit_code, phase failed/train_complete, preflight,
bảy guards, cache/evaluation events, failure_reason khi lỗi, checkpoint/lock khi hoàn tất.
Mỗi guard có name, status PASS/FAIL/UNVERIFIED, expected, observed, evidence, failure_reason.
Giá trị chưa quan sát được là null; không suy diễn PASS. Exit2 chặn train/success.

## 5. Bảy guard

| Guard | File/hàm | Thời điểm và điều kiện | Evidence |
|---|---|---|---|
| 1 Dataset | worker.run_worker/datasets | Sau Trainer, trước train; ba dataset không rỗng, loader có batch và batch thực có graph/node | Counts graph và antigen riêng, protein IDs, actual_batch_checked |
| 2 Train hash | preflight.validate_splits | Trước Trainer; JSON strict, unique, disjoint, N configurable, exact train hash và test manifest | Danh sách train/test, N, hash, path |
| 3 Cache | preflight.validate_cache | Trước Trainer; files/stamp/manifest/content hashes/provenance/radius/split/metadata/groups/membership | Content digest, cache graph count, membership và path mỗi split |
| 4 Load-only | worker.load_only | Bao quanh constructor/train; chặn build/save trước body, yêu cầu đúng hai train/test load events | Events với path/split/graphs sau lọc; load_failed/blocked events khi lỗi |
| 5 Threads | worker.run_worker/threads | Set2 sau imports theo policy; kiểm sau Trainer và ngay trước train | Observed get_num_threads, mismatch không train |
| 6 Model | worker.run_worker/model_check | Model của chính Trainer; trước forward/train | Count parameters, model attribute + get_config use_region_gru |
| 7 Python/fingerprint | preflight.validate_environment/reference; worker.split_check | Exact Python/libs; reference FP; actual val từ dataset, per-seed expected và peer nếu có; không leakage | Python, reference FP, actual FP, sorted validation IDs, peer_checked |

Train hash dùng đúng `sha256(json.dumps(train_list).encode()).hexdigest()[:12]` của
prepare_run.py, giữ thứ tự và default serialization; không dùng `_encode()` cho train hash.
Reference fingerprint thực hiện đúng thuật toán prepare_run.py trong subprocess hashseed0,
seed0. Actual fingerprint dùng sorted unique actual protein IDs, join `|`, SHA256[:12].
Không yêu cầu actual FP bằng reference hoặc bằng FP của seed khác.

Cache manifest mới là **contract đề xuất cần duyệt**, không phải file đã có từ upstream:
`data/region_cache/manifest.json`, keys train_hash/radius/provenance/files. Mỗi split
có sha256/num_samples/antigens. `cache_hash=SHA256(_encode(manifest))`. Cache membership
phải khớp manifest và là subset của đúng split; subset cho antigen không sinh graph
phải được ghi nhận/duyệt, không được worker tự hợp thức hóa.

Đọc file hash theo block 1 MiB; HDF5 duyệt từng group metadata/required fields/shapes,
không load toàn bộ cache tensor vào RAM. Không xóa cache hỏng, không tạo stamp/manifest.
Cache count trước lọc được ghi riêng actual graph/antigen counts sau lọc.

## 6. Runtime hooks và approval policy

| Policy | Tác động | Trạng thái |
|---|---|---|
| load_only | Wrap _load_cache, chặn _build_dataset/_save_cache/_save_cache_hdf5 | Opt-in fixture; thật chưa duyệt |
| threads_after_import | torch.set_num_threads(2) sau source imports | Opt-in fixture; thật chưa duyệt |
| batch_probe_rng_restore | Đọc một batch từ loader đã tạo; snapshot/restore RNG | Opt-in fixture; thật chưa duyệt |
| defer_test | Thay binding trainer.evaluate_model; validation exact antigens được phép, test trả None | Opt-in fixture; thật chưa duyệt |
| train | Cho phép gọi fake Trainer.train sau toàn bộ guards PASS | Không cho train thật |

Hooks khôi phục original bindings trong finally kể cả khi lỗi. Các call eval bị từ chối
được ghi event, kể cả Trainer nuốt exception thì completion vẫn thất bại. Không dùng
regex log để quyết định model/cache/metric.

Batch probe không tạo thêm loader hoặc model; chạy sau model initialization, trước train.
Binding thật snapshot Python/numpy/torch CPU RNG và chỉ hỗ trợ defaults num_workers=0,
generator=None. Chưa xác minh PyG collation/dataset side effects trên runtime thật; không
coi test fake RNG là bằng chứng tương đương khoa học. GPU RNG không được truy cập ở test này.

## 7. Checkpoint và eval artifacts

`validate_checkpoint()` yêu cầu best_auprc_model.bin, safe path, SHA256, exact provenance
seed/branch/config/source, exact model config, exact state_dict keys/shapes. Không gọi
RoBep.load và không có fallback partial matching. Binding reader thật chuẩn bị dùng
torch.load(map_location='cpu', weights_only=True), chưa chạy trên checkpoint thật.

Sau fake train, worker đo digest của checkpoint vừa sinh, kiểm cấu trúc và lưu selection
sidecar. `lock_checkpoint()` từ chối overwrite sidecar. Final eval interface kiểm sidecar
khớp checkpoint, rehash trước/sau; chỉ evaluator có marker fixture và policy riêng được gọi.
Đây là khóa lựa chọn bằng evidence, không phải filesystem immutability hay bảo vệ trước
một tiến trình có quyền sửa cả file lẫn manifest. Real acceptance cần mount/ownership phù hợp.

Final eval fixture chỉ best AUPRC, radius18.0, k7, split=test. Tách biệt với validation
k-evaluation trên best MCC của source. `validate_predictions()` lấy probability_metrics.auprc,
kiểm đủ unique test proteins, labels nhị phân, arrays cùng length, probabilities hữu hạn
[0,1], giữ floats không làm tròn; recompute pooled non-interpolated AP có xử lý score ties.
Không lấy trung bình per-protein pr_auc. expected_labels optional dùng đối chiếu bootstrap
giữa run/nhánh; cần cung cấp label manifest thật đã chốt trước đánh giá chính thức.

Chưa chạy sklearn để đối chiếu số học runtime; fixtures kiểm trường hợp hoàn hảo và ties.
Không triển khai thuật toán bootstrap hoặc quyết định thống kê ở Phase 3.

## 8. Tích hợp orchestrator/ResultManager

Tái sử dụng schedule/planned_argv/execute_process/verify_source và JSON atomic của Phase 1/2.
Không viết lại scheduler 30 runs. `launch_fixture_worker()` kiểm completion identity,
phase, exit và bảy guards; trả completion/evidence/log cho parent. `record_fixture_completion()`
đối chiếu payload với file evidence, lưu void qua manager khi lỗi, giữ train_complete pending.

ResultManager là API storage/schema cũ, không tự biến chuỗi checkpoint_path thành bằng
chứng xác minh file. Phase 3 không có đường gọi save_success từ worker completion.
`canonical_success()` luôn lỗi để không điền duration/RAM/VRAM giả. Sau Phase 4/5 phải
có all-pass evidence, checkpoint/final-eval artifacts hợp lệ và monitor thật mới tạo record.
Mock legacy Phase 2 vẫn chỉ ghi synthetic records trong workspace riêng phục vụ regression.

## 9. Kết quả unit tests — ĐO ĐƯỢC LOCAL

Lệnh:

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -q
```

Kết quả cuối trên Windows, Python 3.11.0: **158 PASS / 0 FAIL / 0 ERROR / 0 SKIP**,
103,229 giây, exit0, OK. Bao gồm toàn bộ 84 tests Phase 1/2 và 74 tests mới Phase 3:
22 preflight + 52 worker/artifact tests. Đây là kết quả kiểm phần mềm, không phải kết quả
thí nghiệm mô hình. Dòng `REAL WORKER LOCKED in Phase 3` trong output là test kiểm khóa
CLI có chủ đích, không phải lỗi suite.

Coverage gồm tất cả nhóm yêu cầu: train hash đúng/sai, overlap, configurable N; cache
missing/corrupt/manifest/membership; không build; empty datasets và no actual batch;
threads/params/branch; exact Python/reference/actual/peer fingerprints; khác seed;
runtime leakage; FAIL/UNVERIFIED chặn train; Trainer một lần; validation vs deferred test;
unapproved hooks; checkpoint missing/hash/keys/shapes/config/provenance; predictions
missing/invalid/coverage/labels/full precision; path escape; train_complete không success;
real adapter/CLI khóa; subprocess environment; RNG restoration trên fixture; void integration.

Đã kiểm parser argparse từ AST của main.py riêng, không import top-level torch/bce/main.
Các regression Phase 1/2 giữ nguyên, gồm full30 mock/resume, timeout/interrupt và collector.

## 10. Đã test bằng mock và chưa xác minh runtime

**ĐO ĐƯỢC:** tests stdlib và subprocess fixture trên local Windows; source Git verifier
PASS repo thật; không module torch/bce được import bởi worker tests; file artifacts chỉ temp.

**CHƯA XÁC MINH:** HDF5 thật (opener injected), Trainer/PyTorch/PyG thật, GPU, package
versions Kaggle, thực tế loader membership/filtering, exact RNG equivalence, fingerprint
hai process với dữ liệu thật, strict reader trên weights thật, evaluation đầy đủ antigen/
region, resource monitoring và persistence Kaggle. Không có kết quả AUPRC dự án mới.

**SUY LUẬN TỪ SOURCE:** hooks tại các binding đã đối chiếu có thể bảo vệ luồng thật khi
được duyệt và acceptance test; đây không phải xác nhận chạy thật đã thành công.

## 11. Checklist BRIEF_Nhat_update.md

- [x] Giữ lịch cố định 15 seeds × 2 branches, flags/env/parameter counts theo plan.
- [x] Bảy guard được triển khai, có evidence và kiểm bằng fixtures.
- [x] N configurable; không tự chốt train hash, FP, versions hoặc cache provenance.
- [x] Load-only chặn build/write trước body; không dùng elapsed time làm ngưỡng phổ quát.
- [x] Reference và actual fingerprint tách biệt; paired seed comparison và leakage checks.
- [x] Đúng best AUPRC; prediction arrays đủ cho interface bootstrap; không dùng log cũ.
- [x] Completion/void riêng; không fake canonical resources hay success.
- [x] Source/plan giữ nguyên; real locked.
- [ ] Runtime acceptance trên Kaggle, hai process actual seed0 FP.
- [ ] Monitor RAM/VRAM/time thật, final approval và bàn giao chạy30 thật.

## 12. Blocker còn lại

N/subset, train/test manifest, historical patch_hash derivation, exact versions, cache
provenance/content/manifest contract, actual FP mỗi seed và policy hooks vẫn cần trưởng
nhóm duyệt. Chưa có chữ ký/trust registry cho approval, fixture marker không thay thế được.

Source paths bị buộc BASE_DIR/data, model/results mặc định dưới repo; real artifact routing,
attempt directory isolation và writable mounts cần chốt/kiểm trước mở entry. Không âm thầm
patch BASE_DIR để chọn data khác. Evaluator còn có đường fallback/skip region/protein và
có thể cần dữ liệu ngoài cache; real preflight evaluation inputs và cấm download phải được
kiểm đầu-cuối, không suy ra từ cache-training guard.

UNVERIFIED, unresolved policy, thiếu monitor hoặc runtime acceptance đều chặn real.

## 13. Công việc dành cho Phase 4

Triển khai monitor đo thật theo định nghĩa ngân sách/time window đã duyệt; liên kết evidence
với run identity/attempt; kiểm cleanup/process-tree, timeout, disk, persistence và resume.
Tích hợp artifact validators vào final acceptance và đường chuyển sang canonical success
khi đủ monitor/eval evidence. Không coi việc hoàn tất monitor tự động cho phép chạy thật;
Kaggle verification và approval khoa học vẫn là điều kiện riêng của Phase 4/5.

Không thực hiện các mục này trong Phase 3.

## 14. Xác nhận source và Git

`verify_source('.')` đã chạy thật và PASS:

- Source ghim: aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3.
- HEAD: 611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb.
- Không source diff ghim→HEAD hoặc HEAD→working tree/index, không untracked source.

`git diff --exit-code HEAD -- src/ main.py plan.md CLAUDE.md results/collect.py .gitignore`
không diff. Git status có thể rỗng vì `.gitignore:1:*` ignore tooling; đã dùng
`git check-ignore -v` và kiểm file tồn tại riêng, không hiểu nhầm status rỗng là chưa tạo file.
`results/runs` và `results/runs.jsonl` trong repo đều không tồn tại sau tests.
Không sửa .gitignore, không stage/commit. Dừng sau Phase 3, giữ real execution khóa.
