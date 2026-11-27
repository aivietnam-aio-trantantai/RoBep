# Phase 6A — Production Integration and Handoff Preparation

Ngày 2026-11-26, Asia/Bangkok. Đây là báo cáo phần mềm, không phải kết quả RoBep.

## 1. Tóm tắt và trạng thái

ĐÃ TRIỂN KHAI: loader configuration/manifest/approval bundle, production request,
worker/eval/finalizer/launcher/backend, artifact routing, template, basic Kaggle smoke
script, hướng dẫn và packager allowlist. Tái sử dụng engine lịch/state/retry/barrier30,
bảy guards, monitor, validators, ResultManager và collector hiện có.

ĐÃ KIỂM THỬ MOCK/DI: **236 PASS / 0 FAIL / 0 ERROR / 0 SKIP**. Production tests dùng
test doubles trong TemporaryDirectory và monkeypatch khóa chỉ trong test process;
không có tham số runtime để bỏ khóa. Không biến test doubles thành approval thực.

ĐÃ KIỂM THỬ RUNTIME THẬT: không train/eval RoBep, không GPU/NVML/Kaggle. Source audit
bằng Git chỉ đọc và tests stdlib local không phải runtime acceptance mô hình.

CHƯA XÁC MINH: official data/cache/runtime approvals, filtered dataset fingerprints,
PyTorch/PyG/HDF5/CUDA/NVML thật, offline read-only input completeness, evaluator fallbacks,
resource overhead/cleanup và persistence Kaggle.

## 2. Production interfaces

- production.load_handoff: verify externally pinned bundle bytes, referenced config/
  manifest file digests, strict config, required approvals gắn config/manifest/source/
  runner hash; từ chối fixture markers. Chỉ đọc, không download/repair.
- production.validate_request: exact request dựng lại từ verified handoff, identity,
  attempt UUID, output roots, deferred policy. Không tin request tự khai approval.
- worker._run_worker: core chung; public run_worker giữ fixture boundary. Production
  train_worker gọi cùng core sau validation và khóa độc lập.
- RoBepAdapter: import đúng origins; set threads2 sau imports; parser/seed/Trainer thật
  đã bind sẵn nhưng không chạy local. Chỉ đổi trainer_module.BASE_DIR trong constructor
  để route output rồi restore; không đổi data/constants BASE_DIR.
- production.evaluation_worker: revalidate train evidence và checkpoint lock/integrity,
  input file hashes, model params, dùng threshold từ selected AUPRC checkpoint, k7/r18,
  explicit official test IDs. Persist full precision probability AUPRC/predictions;
  không lưu binary metrics tối ưu trên test làm bằng chứng.
- production.finalizer: shared _finalize, yêu cầu PRODUCTION completion/eval và MEASURED
  resources. Không dùng approved-fixture/MOCK evidence để tạo success.
- production.launch: sys.executable -B -m experiments.production; stdout/stderr file,
  monitor gắn PID/attempt, UUID CUDA visibility và fixed env. Không execute main.py.
- ProductionBackend nối cùng pipeline._run_pipeline; barrier đủ30 checkpoint trước test,
  canonical JSON/JSONL incremental, resume/retry/history giữ semantics cũ.

Worker CLI và parent đều có khóa; private core là cơ chế tái sử dụng nội bộ, không phải
security sandbox chống caller tự sửa Python. Approval checksum bảo vệ integrity trong
trusted handoff, không chứng minh chữ ký reviewer; nhóm phải xác nhận nguồn độc lập.

## 3. Đối chiếu source và blockers tương thích

| Source | Binding / kết luận |
|---|---|
| main.py:19, :125 | Parse args và set_seed, không gọi main() |
| trainer.py:22 | Import đặt12threads; worker đặt2 sau import, recheck trước train |
| trainer.py:112, :142, :150, :155 | Một Trainer tạo loader/model; output route attempt; best AUPRC path |
| trainer.py:281, :287 | AUPRC checkpoint chọn bằng val node_auprc; best MCC không làm final selection |
| trainer.py:334, :347, :811 | Test calls defer qua approved hook; validation exact antigens, k_list chỉ7 |
| data.py:475, :489, :675 | Cache source path; build/save blocked; swallowed load failure bị guard bắt |
| data.py:1243–1264 | Actual val lấy từ cached dataset sau filtering; reference FP không thay actual FP |
| RoBep.py:401, :449–465 | Checkpoint dict; loader auto-match keys nên validator kiểm exact keys/shapes trước eval |
| results.py:12, :135, :153, :201 | Exact evaluator args; skips protein caught bằng coverage; AUPRC pooled; save_results=False để tránh model_name chưa gán khi output_dir explicit |
| antigen.py:892, :906, :2812 | Source eval có fallback và tạo/tải missing inputs; phải kiểm offline/read-only mounts và input completeness trước mở khóa |
| prepare_run.py | Chỉ dùng thuật toán train hash/reference FP đã có; không execute vì script sửa/copy/xóa cache/data |

Không bỏ guard khi hook chưa được acceptance. Runtime region skip/fallback hoặc asset
generation không thể được chứng minh an toàn chỉ bằng prediction protein coverage;
đây là blocker Phase 6B/6C thực sự, không đánh dấu đã xác minh.
Đối chiếu thêm antigen.py:715–779: key sphere dùng `f"r{radius}"`; final eval float18.0
tìm `r18.0`, không tự coi file có key `r18` là tương thích. Cần kiểm cache chính thức,
không đổi key hoặc dựng lại ở Phase6A.

## 4. Hard locks

production.require_runtime luôn raise PHASE6A_REAL_LOCKED, không đọc boolean/env.
Parent run_handoff, production launcher, worker/eval/finalizer, RoBepAdapter import và
production CLI đều qua boundary này. Legacy Phase2 real/Phase5 planning/fixture eval
vẫn khóa. Dù bundle cấu trúc đầy đủ và checksum đúng cũng chưa được chạy thật.

## 5. File tạo/sửa

Tạo: experiments/production.py, kaggle_smoke.py, package_handoff.py;
production_config.template.json, production_manifest.template.json,
production_handoff.template.json; tests/test_production.py; HANDOFF.md;
KAGGLE_SMOKE.md; PHASE6A_REPORT.md; ZIP và checksum sidecar.

Sửa: experiments/worker.py (shared core/routing/adapter bindings), finalizer.py
(shared domain validation), pipeline.py (shared engine + production backend/CLI),
experiments/README.md (Phase6A entry/handoff). Không sửa scientific source hoặc tests cũ.

## 6. Tests

Lệnh cuối: `python -B -m unittest discover -s tests -p 'test_*.py' -v`.
Kết quả cuối trên Windows local: **236 PASS / 0 FAIL / 0 ERROR / 0 SKIP**,
`Ran 236 tests in 562.542s`, `OK`, exit code0. Bao gồm toàn bộ226 tests cũ và
10 production DI tests có mục tiêu, không chạy Trainer/evaluator thật. Ca full30 MOCK,
resume/restore và fault injection Phase5 đều PASS sau refactor engine dùng chung.

Coverage mới: loader thiếu approval/manifest/invalid config; request tampering/isolation;
all hard locks; worker đủ7guards; subprocess argv/env/monitor; selected checkpoint/eval
arrays/threshold; finalizer domain MEASURED và missing resources; shared engine dispatch;
adapter output binding cleanup; ZIP inventory/checksum/exclusions.

Trong kiểm tra giữa chừng, một regression assertion về thông điệp lỗi resource domain
không khớp sau refactor; đã giữ expected-kind trong message. Không tính lượt lỗi là PASS.

## 7. ZIP inventory/checksum

RoBep_Experiment_Tooling.zip gồm allowlist FILES trong experiments/package_handoff.py,
relative paths giữ nguyên, cộng TOOLING_INVENTORY.json với SHA256 từng member.
Checksum toàn ZIP ở RoBep_Experiment_Tooling.zip.sha256; file này nằm ngoài ZIP để tránh
checksum tự tham chiếu. Báo cáo trong ZIP không nhúng hash của ZIP chứa chính nó.
Packager kiểm exact inventory, CRC và SHA256 nội dung từng member khớp file gốc.

Không gồm .git, src/main.py, dataset/cache/checkpoints, environments/__pycache__,
MOCK workspaces/kết quả thực nghiệm, private config/approval/credentials. Danh sách
chính xác có trong inventory, không glob toàn workspace.

Inventory: **38 file bàn giao + 1 TOOLING_INVENTORY.json = 39 ZIP entries**. Đã đối chiếu
toàn bộ file experiments/ với allowlist, không thiếu file nào. Các Python files đã parse
AST thành công; thao tác này không thực thi script smoke.

```text
experiments/__init__.py
experiments/config.py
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
experiments/production.py
experiments/kaggle_smoke.py
experiments/package_handoff.py
tests/test_result_manager.py
tests/test_experiment_runner.py
tests/test_preflight.py
tests/test_worker.py
tests/test_monitor.py
tests/test_finalizer.py
tests/test_pipeline.py
tests/test_production.py
experiments/README.md
experiments/RESULT_SCHEMA.md
experiments/experiment_config.example.json
experiments/production_config.template.json
experiments/production_manifest.template.json
experiments/production_handoff.template.json
EXPERIMENT_RUNNER_ANALYSIS.md
HANDOFF.md
KAGGLE_SMOKE.md
PHASE1_REPORT.md
PHASE2_REPORT.md
PHASE3_REPORT.md
PHASE4_REPORT.md
PHASE5_REPORT.md
PHASE6A_REPORT.md
TOOLING_INVENTORY.json (generated inside ZIP)
```

## 8. Checklist BRIEF

| Yêu cầu | Kết quả |
|---|---|
| Hai sản phẩm schema + vòng30 | Giữ schema/result manager, dùng chung scheduler/engine |
| N configurable, science fixed | Template null; plan constants validate |
| Bảy phép kiểm | Shared worker core, không duplicate/skip guards |
| Source/env/params/FP/cache | Approval/manifest + preflight/runtime checks, chưa acceptance thật |
| Resource peak/time theo PID | make_monitor + MEASURED finalizer contract; chưa NVML target |
| JSONL mỗi run, void/history/resume | Shared Phase5 engine và collector nguyên bản |
| Test cuối, best AUPRC, k7/r18 | Global barrier, checkpoint lock, exact predictions validation |
| Không fake approvals/results | Independent lock, production domain, temporary test doubles only |
| Handoff đầy đủ | HANDOFF.md, templates, smoke guide/script, ZIP/inventory/hash |
| Không đổi source/science | Git audit cuối và SHA pinned; không stage/commit |

## 9. Việc cụ thể trên Kaggle và thông tin nhóm cung cấp

Theo KAGGLE_SMOKE.md: verify ZIP/source; pin exact env; basic import/operator/CUDA/NVML/
PID workload/filesystem smoke; dry-run/full MOCK/regression Linux; persistence qua phiên.
Tất cả basic tests không cần dataset. Official loader/Trainer acceptance là giai đoạn
riêng được nhóm duyệt; không dùng test set debug.

Nhóm chốt N/subset và official datasets/cache provenance; cung cấp patch_hash derivation,
mounts chỉ đọc và data đầy đủ cho validation/final eval; review policies hooks/deferred/
resource/duration/output; nhận measured versions/FP/GPU mapping từ tool rồi duyệt baseline.
Không yêu cầu tự nhập tài nguyên hay băm bằng tay. Bảng phân công field nằm trong HANDOFF.md.

Sau khi có runtime evidence thật và approval có nguồn kiểm soát, review riêng việc mở
khóa release; không sửa JSON để bật train. Restore production giữ approved mount paths,
path migration và hard-kill recovery cần acceptance; không tự xóa lock hoặc re-seal.

## 10. Xác nhận phạm vi

Source ghim aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3; HEAD hiện tại
611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb. verify_source('.') PASS; git diff --exit-code
HEAD -- src/ main.py plan.md CLAUDE.md results/collect.py .gitignore không có thay đổi.
results/runs và results/runs.jsonl chính thức vẫn không tồn tại. Tooling bị pattern *
ignore; kiểm file inventory riêng, không suy từ git status rỗng. Không train/eval thật, không dựng/tải cache/dataset,
không cài dependency, không sửa plan, không commit. Dừng Phase6A, không thực thi Phase6B/6C.
