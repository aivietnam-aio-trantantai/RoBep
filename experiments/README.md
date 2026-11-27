# Experiment tooling — Phase 1–6A

## Phase 6A — production có điều kiện và bàn giao

Xem `HANDOFF.md`, `KAGGLE_SMOKE.md` và `PHASE6A_REPORT.md` tại repo root. Module
`production.py` cung cấp verified handoff/request, worker/eval/finalizer và backend
cho cùng engine `pipeline._run_pipeline`. Template production giữ null cho các giá trị
chưa chốt. Production vẫn khóa độc lập bằng `PHASE6A_REAL_LOCKED`; DI tests không phải
runtime acceptance. Không có cờ bật train thật.

`--mode handoff-check --bundle <file> --bundle-sha256 <hash độc lập> --workspace <path>`
kiểm read-only bundle đã được nhóm cung cấp. Kết quả vẫn executable=false. API
`production_plan` cũ chỉ là checklist Phase5, không thay loader mới hay chứng minh approval.

Đóng gói: `python -B -m experiments.package_handoff`. ZIP chỉ chứa allowlist `FILES`
trong module này, thêm `TOOLING_INVENTORY.json`; checksum ngoài ZIP có hậu tố `.zip.sha256`.
Inventory này thay danh sách28file của Phase5 bên dưới cho bàn giao hiện tại. Không đưa
config/approval/data/runtime outputs thật vào ZIP. Basic Kaggle smoke đã chuẩn bị,
không chạy trên local trong Phase6A.

Entry tích hợp hiện tại là `python -B -m experiments.pipeline`; xem mục Phase 5 bên dưới và `PHASE5_REPORT.md` ở repo root. Pipeline MOCK nối worker, bảy guards, monitor và finalizer; real execution vẫn bị khóa. Phần Phase 2 sau đây mô tả CLI mock ban đầu, không phải full E2E pipeline.

## CLI Phase 2

Phase 2 hỗ trợ configuration, lịch 30 run, dry-run, **MOCK subprocess**, state/failure/resume và snapshot JSONL. **Real mode bị khóa**, kể cả cấu hình đã hết null. Không có training worker, runtime guards hoặc RAM/VRAM monitor thật. Không import torch/bce, không sử dụng GPU/dataset/cache.

## Chạy từ repository root

Dry-run không ghi file, không gọi subprocess, không xác minh Git và không chạy lệnh train được in:

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode dry-run
```

MOCK trong workspace riêng ngoài repository, có thể resume:

```powershell
$mockWorkspace = Join-Path ([System.IO.Path]::GetTempPath()) 'RoBep-MOCK-demo'
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode mock --mock-workspace "$mockWorkspace" --max-runs 2
```

Chạy lại lệnh trên để tiếp tục tối đa hai attempts mới; bỏ `--max-runs` để làm hết lịch còn lại. Đó là giới hạn phiên MOCK, **không thay đổi seeds 0..14 hay tổng 30 specs**. Nếu bỏ `--mock-workspace`, chương trình tạo thư mục temp mới, giữ lại và in path để bạn tiếp tục bằng chính path đó. Không dùng mỗi lần một workspace mới nếu muốn resume.

MOCK failure trên workspace mới:

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode mock --mock-workspace "$mockWorkspace" --mock-run base_seed00 --mock-behavior failure
```

Nếu run đã success, scenario không chạy lại run đó. Sau failure, retry cần explicit, không căn cứ vào AUPRC:

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode mock --mock-workspace "$mockWorkspace" --retry-void --max-runs 1
```

Các scenario: `success`, `failure`, `timeout`, `missing`, `invalid_json`, `wrong_params`, `wrong_fingerprint`, `interrupt`, `train_complete`. Mặc định một scenario chỉ áp dụng cho `--mock-run` (mặc định base_seed00), các specs khác success. Timeout theo `timeout_sec` cấu hình; fake worker ngủ dài để parent kiểm kill/reap.

```powershell
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode real
```

Lệnh real luôn exit 2 với `REAL MODE LOCKED`, trước khi load config hay tạo process. Không có cờ override.

## Configuration schema

Xem `experiment_config.example.json`. Field không biết bị từ chối để bắt typo; file JSON không nhận duplicate keys hoặc NaN/Infinity. Path tương đối resolve từ **thư mục chứa config**, vì vậy example `paths.repository=".."` trỏ tới repo root.

| Nhóm | Quy tắc |
|---|---|
| source_sha | Chính xác `61462c30adeadba2a637b7029f33fb62942f70c8` |
| seeds / branches | Chính xác `[0..14]`, `["base","bigru"]`, đúng thứ tự |
| radius / k | Integer 18 / 7, không cho thay đổi |
| device_id | Integer ≥0; chỉ dùng trong planned specification, mock không sử dụng GPU |
| execution_policy | `sequential` |
| environment | PYTHONHASHSEED="0", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4" |
| expected_cpu_threads | Integer 2; chưa phải runtime guard thật |
| expected_n_params | base=4758039, bigru=5725239 |
| n_antigens | Positive integer hoặc null; không default 250 |
| train_hash / patch_hash / split_fp | 12 lowercase hex hoặc null; không tự xác minh giá trị |
| val_split_fp_by_seed | null hoặc object seed-string 0..14 → 12 hex/null; unresolved bao gồm seeds chưa có |
| cache_hash | Full 64 hex hoặc null; format đề xuất, provenance chưa chốt |
| versions | python/torch/torch_geometric/esm: null hoặc nonempty string; Python major.minor.patch |
| paths | repository bắt buộc; data/cache/results/state/artifacts nullable |
| timeout_sec | Number hữu hạn >0, giới hạn lifecycle subprocess, không phải cấu hình học |
| retry_void | Boolean; default example false; CLI --retry-void explicit bật |
| evaluation_policy | null, deferred hoặc per_run; **không được thực thi** ở Phase 2 |

Unresolved values không cản dry/mock. Mọi real execution vẫn bị khóa. Cấu hình giữ null cho thông số khoa học chưa chốt; không ghi synthetic hashes ngược vào config.

MOCK sử dụng profile tổng hợp **riêng**, có `artifact_kind=MOCK`, hash từ text “MOCK ...”, library labels `MOCK-no-*`, N lấy từ cấu hình nếu có, nếu không dùng fixture nhỏ 3 antigen. Các peak=0, duration=0, AUPRC=0.25 là fixture, **không phải đo tài nguyên hoặc kết quả thí nghiệm**. Checkpoint là text MOCK, predictions là JSON MOCK rỗng. Manifest giữ cả scientific config chưa hoàn tất và synthetic profile để không nhầm provenance.

## API

- `load_config(path)` / `ExperimentConfig.from_mapping(mapping, base_dir)`: validate cấu hình.
- `config.unresolved()` / `config.path(key)`: lấy blockers cấu hình/path đã resolve.
- `schedule(config)`: 30 RunSpec gồm identity, branch, seed, device, expected_n_params.
- `planned_argv(spec)`: list dùng sys.executable, `-u main.py --mode train --val --k_list 7 --radii 18 --seed ... --device_id ...`; chỉ bigru có `--use_region_gru`. **Chỉ tham chiếu, không execute.**
- `dry_run(config)`: dict để serialize/in, không side effects.
- `verify_source(repo, sha=PINNED_SHA)`: Git read-only audit, không checkout/repair.
- `execute_process(argv, environment, cwd, log_path, timeout)`: boundary subprocess có thể tái sử dụng ở Phase 3; stdout/stderr ghi thẳng file, không PIPE; trả ProcessOutcome.
- `run_mock(config, workspace, behaviors=None, max_runs=None, retry_void=None, executor=..., source_verifier=..., resume_validator=...)`: orchestrator MOCK. DI dùng cho test và điểm tích hợp Phase 3, không phải real mode.
- `validate_mock_artifacts(record, workspace)`: chỉ kiểm mock marker, path containment/file presence và SHA256 text checkpoint. Phase 3 phải thay bằng actual provenance trước skip success thật.
- `main(argv=None)`: CLI return 0 cho dry-run/partial/complete, 1 cho failure/interrupted/retry_required/collector error, 2 cho invalid config/source/workspace/real lock.

## Source verification

Trước mock session, chạy Git với argv list, timeout:

1. `cat-file -e SHA^{commit}`.
2. `diff --exit-code SHA HEAD -- src/ main.py`.
3. `diff --exit-code HEAD -- src/ main.py` — bao gồm staged và unstaged.
4. `ls-files --others -- src/ main.py` — **không exclude ignored**, tránh pattern `*` che source mới.

Không tự bỏ qua pyc/egg-info untracked: nếu có phải xem xét. Tất cả subprocess Python của mock dùng `-B` và PYTHONDONTWRITEBYTECODE. Dry-run chỉ thông báo chưa audit source, không tuyên bố source verified.

## Workspace, lifecycle và state

Workspace MOCK phải nằm ngoài repo chính thức và repo trong config, không phải ancestor của repo; reject symlink/junction escape và workspace có nội dung không mang manifest MOCK. Không sử dụng paths.results/state/artifacts thật trong config khi mock.

```text
<mock-workspace>/
  MOCK_MANIFEST.json             # scientific config, synthetic profile, source audit
  results/runs/<branch>_seedNN.json
  results/runs.jsonl             # partial/complete MOCK snapshot
  results/history/*.archive      # prior void/snapshots
  state/progress.json
  state/<branch>_seedNN.json      # current phase/attempt
  artifacts/MOCK_<identity>_<uuid>/
    MOCK_request.json
    MOCK_worker.log
    MOCK_result.json             # có thể thiếu/hỏng theo scenario
    MOCK_checkpoint.txt
    MOCK_predictions.json
    state.json                   # evidence từng attempt
```

Unique attempt ID; state ghi atomic trước spawn và sau kết quả. Env thiết lập trước interpreter startup; thêm CUDA_VISIBLE_DEVICES rỗng. Worker riêng chỉ dùng stdlib, không main.py. stdout/stderr redirect trực tiếp log nên không deadlock vì pipe đầy. Parent chờ có timeout; POSIX dùng process group, Windows dùng taskkill /T /F; kill/reap process khi timeout/KeyboardInterrupt. Windows fallback kill parent nếu taskkill không chạy được; không coi đây là production job-object containment hoàn chỉnh.

Exit0 chưa đủ: payload phải parse được, marker/mock identity đúng, schema/params/fingerprint/manifest đúng và mock artifacts có đủ. Payload `train_complete` phải đúng attempt/identity và lưu state riêng, không có AUPRC canonical, không tự chuyển sang eval. Train_complete không được tính trong 30 success; resume giữ trạng thái chờ phase đánh giá tương lai, không quyết định policy test.

Failure: lưu void reason, exit code/state/log/attempt evidence; gọi collector adapter; dừng phiên tại failure đầu. Lần tiếp theo cần retry_void explicit. Retry thất bại nữa cũng archive void trước. Không retry tự động, không nhìn AUPRC để quyết định retry. Không hỗ trợ resume giữa epoch.

Resume dùng scan(), chỉ skip success hợp lệ và pass resume_validator; record hỏng/conflicting làm dừng, không skip/overwrite. State running bị bỏ dở được ghi interrupted/void và giữ attempt cũ; cần retry explicit. Corrupt state/manifest bị từ chối. Config fingerprint khóa khoa học và paths; thay retry_void/timeout được phép vì operational, thay config khác chặn. Profile/source HEAD/runner version khác cũng chặn, không tự ghi provenance cũ cho runner mới.

Lock `.orchestrator.lock` ngăn hai orchestrator trên cùng workspace; `.result_manager.lock` bảo vệ canonical writes. Hard process kill có thể để stale lock: kiểm process đã chết rồi mới gỡ thủ công; không tự steal lock. Không có bảo đảm mất whole filesystem/Kaggle session; persistence thực thuộc phase sau.

## Phase 5 — end-to-end acceptance và bàn giao

`pipeline.py` là luồng E2E mới. Mock Phase 2 vẫn giữ nguyên cho regression; chỉ luồng
Phase 5 đi qua worker Phase 3, monitor/finalizer Phase 4 và collector trong cùng pipeline.
`fixtures.py` cung cấp adapters stdlib riêng, không import test modules, torch, bce,
psutil hoặc NVML. Không có GPU workload. Các cache/checkpoint nhỏ là JSON MOCK, không
phải HDF5/model weights thật. Cấu hình khoa học đầu vào không bị sửa: profile tổng hợp
được lưu riêng trong MOCK_config.json, mặc định6 protein giả khi N chưa chốt.

Các lệnh từ repo root, workspace phải ở ngoài repo:

```powershell
# Chỉ xem lịch/flags/unresolved, không ghi file hay chạy worker:
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode dry-run

# Toàn bộ30 train processes giả, sau đó30 final-eval processes giả:
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-E2E-Phase5" --mode mock

# Dừng sau5 process attempts; seed schedule vẫn0..14 × base/bigru:
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-E2E-Partial" --max-steps 5

# Kiểm tiến độ và toàn bộ workspace hashes, không chạy thêm:
python -B -m experiments.pipeline --workspace "$env:TEMP\RoBep-E2E-Partial" --mode progress

# Resume: cùng config/workspace, không dùng --max-steps hoặc đặt budget phiên mới:
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-E2E-Partial"

# Retry void phải explicit; giữ mọi attempt/eval directory cũ:
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-E2E-Partial" --retry-void

# Mô phỏng chuyển phiên bằng copy được kiểm hash; destination phải trống:
python -B -m experiments.pipeline --mode restore --restore-from "$env:TEMP\RoBep-E2E-Partial" --workspace "$env:TEMP\RoBep-E2E-Restored"
```

Mỗi bước tiêu thụ budget là một train hoặc eval process attempt; không tính skip,
collector hay source check. Sau30 bước train thành công, có30 train_complete nhưng
chưa success. Chốt toàn bộ30 checkpoint trước final eval. Một checkpoint thiếu/hỏng
chặn barrier. Mỗi success đi qua finalizer rồi cập nhật runs.jsonl ngay; đủ30 mới
require_report được chấp nhận. Không suy luận khoa học từ metric giả của acceptance.

Output layout:

```text
MOCK_pipeline.json       # source audit, original scientific config, tooling hash
MOCK_config.json         # separate synthetic fixture config, portable relative paths
MOCK_data_manifest.json  # synthetic train/test/cache/labels
MOCK_source/data/        # tiny JSON fixture inputs, never project dataset/cache
MOCK_seal.json           # exact workspace file hashes at clean session boundary
preflight/               # parent preflight evidence
state/<branch>_seedNN.json
MOCK_<identity>_<uuid>/
  request.json, worker.log, completion.json, train_resources.json
  model/best_auprc_model.bin, model/checkpoint_lock.json
  eval_<uuid>/request.json, worker.log, resources.json, evaluation.json
  resource_evidence.json
results/runs/            # one canonical MOCK success/void JSON per planned run
results/runs.jsonl       # generated snapshot, not committed
results/history/        # ResultManager archives
history/                # prior state for explicit train retries
restore_history/        # original JSON snapshots and path-rebase audit
events.json, progress.json
```

Read completion.guards for PASS/FAIL/UNVERIFIED, preflight for hashes/environment,
train/eval resources for PID/phase/attempt, selection lock for checkpoint provenance,
evaluation.json.result for full-precision mock predictions. events.json records checkpoint
barriers and collector counts. Failure raises/returns failed with evidence retained;
collector_error after success does not turn that success into void. Resume revalidates
schema/provenance/hashes and reruns finalizer read validation before skipping success.

Clean max-steps stop, worker failure/timeout/interrupt and explicit retry are supported.
train_complete resumes at eval, never automatically retrains; failed eval gets a new
eval folder under the same selected checkpoint attempt. Failed train gets a new attempt.
No mid-epoch resume. Hard-kill parent may leave a stale lock/unsealed workspace; it is
rejected for manual inspection, never silently trusted or overwritten. Verify no live
process before any manual lock recovery; do not edit the seal to bypass a mismatch.

Restore checks every copied byte before rebasing absolute JSON artifact references.
Original JSON evidence is archived; relative configuration paths keep configuration_hash
stable. Dependent artifact hashes and collector snapshot are rebuilt and a restore audit
is saved. A later resume must validate all records again. This is a local two-workspace
acceptance workflow, **not verified Kaggle persistence**, and is not a backup service.

Production readiness (read-only):

```powershell
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace "$env:TEMP\RoBep-Readiness" --mode production-plan
```

`production_plan` checks an actual source audit and the declarations/evidence contract
for config, data/cache, environment, hooks, evaluation, resources and runtime acceptance.
Dependency injection tests verify no adapter/Trainer/executor/monitor is called by this
check. approved-fixture never satisfies production requirements. Config may represent
approved-production resource declarations, but those declarations alone authorize nothing.
`run_production` and both real CLIs stay locked even with a structurally complete checklist.
RoBepAdapter entry and production finalizer boundary remain locked. See PHASE5_REPORT.md
for exact Phase6 runtime/approval/interface work; this is not a ready-to-train release.

### File bàn giao — không bỏ sót do .gitignore pattern `*`

Clone đúng repository trước; verify pinned source SHA. Chuyển nguyên các file tooling sau,
giữ relative paths, không thay source/collector/plan. Không tự commit hoặc sửa .gitignore.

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

Các file source, main.py, prepare_run.py, results/collect.py, BRIEF_Nhat_update.md,
CLAUDE.md, plan.md và Git metadata phải có từ checkout chính thức. Không chạy tooling
standalone rồi bỏ source verification. Chạy toàn suite bằng unittest discover như dưới.

## Phase 4 — monitor và finalizer

`monitor.py` cung cấp PsutilBackend, NvmlBackend, ResourceMonitor và make_monitor.
Dependencies được import lazy, không cài tự động và không import torch/bce trong parent.
`execute_process(..., monitor=...)` lấy sample ngay sau spawn rồi tại mỗi interval trong
vòng chờ child; logs ghi trực tiếp file. Không tạo thread monitor. Finish lưu evidence cả
khi exit lỗi, timeout, interrupt hoặc launch failure. Native backend quá chậm có thể làm
trễ sampling/timeout; cần kiểm tại runtime mục tiêu.

`monitor` là config optional để tương thích Phase 1–3. Interval đề xuất 1 giây;
resource_policy/duration_policy = null hoặc proposal cho runtime chưa duyệt;
gpu_uuid=null khi chưa xác minh; required luôn [ram, vram, duration]. Marker
approved-fixture chỉ dành cho tests, không phải phê duyệt khoa học.

Ví dụ wiring cho workload CPU được phép hoặc fixture (không mở khóa project worker):

```python
from experiments.monitor import make_monitor
monitor = make_monitor(config, identity, resource_path, child_environment,
                       cuda_ordinal_uuids=verified_cuda_ordinal_uuids)
outcome = execute_process(argv, environment=child_environment, cwd=workspace,
                          log_path=log_path, timeout=timeout, monitor=monitor)
```

Identity có branch/seed/attempt_id/phase/configuration_hash; phase chỉ train/final_eval.
`make_monitor` dùng backend thật, kind=MEASURED, không có quyền tạo success thật.
Fixture tests inject backends và đánh dấu MOCK_PHASE4. `launch_fixture_worker` có
`monitor_factory(identity, resource_path)` để nối monitor vào executor cũ; không truyền
factory thì giữ behavior Phase 3 nhưng không có evidence để finalization Phase 4.

CUDA mapping: không giả định logical ID bằng NVML index. UUID visibility map trực tiếp
sang inventory; numeric hoặc unset CUDA_VISIBLE_DEVICES cần bảng CUDA ordinal→UUID
đã xác minh riêng, tính đến CUDA_DEVICE_ORDER. UUID mong đợi phải khớp; VRAM chỉ lấy
worker/descendant PID, dedup compute/graphics. Empty visibility/unknown/MIG/error trả
unavailable. MPS/container PID namespace chưa acceptance; không tự coi được hỗ trợ.

`finalizer.finalize_fixture(request, completion_path, evaluation_path=..., resource_paths=...,
model=..., checkpoint_reader=..., log_path=..., manager=...)` kiểm toàn bộ persisted evidence
và gọi ResultManager.save_success chỉ với record MOCK ngoài repo. Request kế thừa Phase 3,
thêm policies.finalize=approved-fixture, expected_repo_head, manifest.test_labels và monitor
policies approved-fixture. Final eval envelope gồm artifact_kind=MOCK_PHASE4,
branch/seed/attempt_id/configuration_hash/phase=final_eval/worker_pid/source_sha,
status=complete/split=test/radius18.0/k7/gpu_uuid/checkpoint_path/checkpoint_hash/result.
`result` là raw evaluator result chứa probability_metrics + protein_results.

Resource paths là mapping train/final_eval tới hai evidence files. Finalizer đối chiếu
root_pid với worker_pid; kiểm lại per-PID totals/peaks/duration thay vì chỉ tin scalar summary.
Không có evaluation_path → train_complete, không ghi success. Sai evidence → exception,
giữ nguyên artifacts/records; parent có thể dùng save_void/collect theo policy retry đã có.
Sau success fixture, gọi manager.collect(collector) và dùng validate_finalized_artifacts
trước resume. Không thay đổi CLI real: entry này vẫn bị khóa.

Hướng dẫn kiểm trên Kaggle và giới hạn phép đo ở `PHASE4_REPORT.md`. Chỉ chuẩn bị tài liệu
cho Phase 5/6; Phase 4 không xác nhận GPU runtime hoặc persistence Kaggle.

## Phase 3 — worker và runtime guards

`preflight.py`, `worker.py`, `artifact_validator.py` bổ sung contract worker và bảy guard.
**Real mode vẫn khóa**, kể cả cấu hình không còn null. Không có lệnh trong Phase 3 để
khởi tạo Trainer thật, train, hoặc eval test thật. `RoBepAdapter` chứa binding đã đối
chiếu source nhưng entry `import_source()` chủ động từ chối; chỉ fake adapter được chạy.

Luồng test: `request → preflight → imports giả → threads=2 → parse args → set_seed →
load-only hooks → Trainer một lần → bảy guards → fake train → khóa checkpoint → train_complete`.
`train_complete` không mang AUPRC/resource placeholders và không vào số success của collector.

API:

- `preflight.run_preflight(config, manifest, ...)`: evidence cho source, paths, train hash,
  cache, exact environment và reference fingerprint. Inject source/environment/HDF5/reference
  probes trong tests; default source verifier tái sử dụng Phase 2.
- `worker.run_worker(request, adapter, preflight_runner=...)`: trả completion payload;
  không gọi ResultManager, không lưu success.
- `run_experiments.launch_fixture_worker(request, fixture_file)`: dùng `sys.executable`,
  environment/timeout/cleanup Phase 2, log và completion riêng trong temp workspace.
  `fixture_file` là **Python test code tin cậy**, không phải input dữ liệu không tin cậy.
- `run_experiments.record_fixture_completion(manager, request, result)`: giữ train_complete
  pending; ghi void và dẫn tới evidence nếu thất bại. Caller dùng `manager.collect()` như Phase 2.
- `artifact_validator.validate_checkpoint(...)`, `validate_predictions(...)`: strict keys/shapes,
  config/provenance, safe paths, labels/probabilities và pooled AP. `final_evaluation()` chỉ
  cho evaluator fixture, policy riêng và selection lock đã lưu.
- `artifact_validator.canonical_success(...)`: luôn từ chối trong Phase 3; chờ monitor/acceptance.

Request gồm `kind="MOCK_PHASE3"`, `approval_scope="fixture-only"`, `branch`, `seed`,
`attempt_id` bắt đầu `MOCK_`, `workspace` ngoài repo, `config`, `config_base`,
`configuration_hash=sha256(_encode(config))`, `manifest`, `policies`, `peer` optional.
Config fixture phải trỏ fake repository riêng. Các policy `load_only`, `threads_after_import`,
`defer_test`, `batch_probe_rng_restore`, `train` đều phải là `approved-fixture`.
Đây chỉ là opt-in cho kiểm thử, **không phải bằng chứng trưởng nhóm duyệt khoa học**.

Manifest data: `train_hash`, `test` là danh sách `[pdb_id, chain_id]` nguyên thứ tự đã chốt,
và `cache`. Cache manifest phải tồn tại ở `data/region_cache/manifest.json`, khớp nguyên
object đã cung cấp, gồm `train_hash`, `radius=18`, `provenance` object không rỗng, `files`:

```json
{
  "train": {"sha256": "<full content digest>", "num_samples": "<positive integer>",
            "antigens": [["<pdb>", "<chain>"]]},
  "test": {"sha256": "<full content digest>", "num_samples": "<positive integer>",
           "antigens": [["<pdb>", "<chain>"]]}
}
```

Đây là mô tả cấu trúc, không phải manifest thực nghiệm hợp lệ. `cache_hash` được đề xuất
là SHA256 của `_encode(cache_manifest)` (JSON UTF-8, sorted keys, indent=2, newline cuối).
Không thay thuật toán train_hash của prepare_run.py. Định dạng cache manifest này cần
duyệt trước runtime thật; preflight chỉ đọc, tuyệt đối không tự viết manifest/stamp.
Membership cache có thể là subset đã được duyệt của split khi antigen không sinh graph;
phải khớp chính xác danh sách trong cache manifest và không lẫn split.

Mỗi guard có `name/status/expected/observed/evidence/failure_reason`. Status chỉ có
`PASS`, `FAIL`, `UNVERIFIED`; chưa tới guard hoặc thiếu manifest vẫn là UNVERIFIED.
Completion gồm `kind`, run identity, config digest, `phase=failed|train_complete`,
`exit_code`, `preflight`, bảy `guards`, `cache_events`, `evaluation_events` khi có,
checkpoint/selection lock khi train_complete. Không field nào được tự nâng thành success.

Runtime hooks được gỡ trong `finally`. Batch probe dùng chính loader sau khi model đã
tạo, snapshot/restore RNG; binding thật chỉ hỗ trợ default `num_workers=0`, `generator=None`.
Không tạo loader/model thử. Chưa chứng minh tính tương đương trên PyTorch/PyG thật.
Validation gate yêu cầu explicit antigens đúng actual val và k=7/radius18; không cho
`split=val` trống. Hai test calls cuối trainer trả về None vì source không đọc kết quả;
chúng được ghi `test_deferred`. Final eval fixture dùng đúng best AUPRC, k7/radius18.

Chạy tests bằng lệnh hiện có:

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Xem `PHASE3_REPORT.md` để biết coverage, nguồn đối chiếu và blocker trước Kaggle.

## JSONL Phase 2

Sau mỗi attempt, manager lưu canonical success/void rồi collect. `CollectionResult.snapshot_path` có thể trỏ partial JSONL; `report_path` chỉ có khi đủ 30. State `partial` khác `complete`; `incomplete` cho empty-success snapshot rỗng. Invalid/conflicts/output mismatch không publish. `require_report()` vẫn chặn partial.

Collector CLI gốc không sửa. Adapter sao script nguyên bytes vào temp, kiểm output khớp valid snapshot rồi atomic publish. Exit1 do thiếu cặp không hủy success; exit0 với một cặp không thành đủ 30. JSONL không commit. Báo cáo Phase 1 ghi hành vi cũ là lịch sử; schema hiện tại và báo cáo Phase 2 mô tả cập nhật này.

## Test

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Tests dùng TemporaryDirectory; source-change tests tạo Git repo giả riêng. Không sửa source ghim, không dùng dataset thật. Worker/runtime guards và monitor/finalizer đã được tích hợp, kiểm thử bằng MOCK qua Phase 5. Production bindings, môi trường/cache và policy eval vẫn cần hoàn tất và được duyệt trước real execution; xem PHASE5_REPORT.md.
