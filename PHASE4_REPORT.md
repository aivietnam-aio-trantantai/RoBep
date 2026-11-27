# Phase 4 — Resource Monitor và Result Finalization

Ngày: 2026-11-26, Asia/Bangkok. Phạm vi: automation theo BRIEF, fixtures cô lập và một
CPU smoke test không dùng dữ liệu/mô hình dự án. Không phải báo cáo thực nghiệm RoBep.

## 1. Tóm tắt công việc

Đã triển khai backend psutil cho process-tree RSS, backend NVML qua nvidia-ml-py cho
per-process VRAM, lifecycle monitor tích hợp executor Phase 2 và finalizer tái sử dụng
validators/ResultManager. Finalizer kiểm completion, guards, provenance, checkpoint,
final evaluation, predictions và resource evidence trước khi tạo record đúng schema.

**Phase 4 chỉ cho phép finalization MOCK trong workspace riêng. Real execution vẫn khóa.**
Không train/eval thật, tải dữ liệu, dựng cache, dùng GPU workload dự án, cài package,
commit hoặc sửa .gitignore. Không có kết quả mô hình mới.

## 2. Danh sách file tạo/sửa

Tạo:

- `experiments/monitor.py`
- `experiments/finalizer.py`
- `tests/test_monitor.py`
- `tests/test_finalizer.py`
- `PHASE4_REPORT.md`

Sửa:

- `experiments/config.py`: optional monitor configuration, validation và unresolved reporting.
- `experiments/experiment_config.example.json`: sampling/policies/UUID/required evidence ở trạng thái proposal.
- `experiments/run_experiments.py`: optional monitor lifecycle; fixture launcher nhận monitor factory.
- `experiments/worker.py`: ghi worker_pid vào completion để đối chiếu resource root PID.
- `experiments/RESULT_SCHEMA.md`, `experiments/README.md`: contracts/usage/limits Phase 4.

Giữ nguyên implementation ResultManager, artifact_validator, source và tests Phase 1–3.
Không tạo subsystem/module ngoài phạm vi yêu cầu.

## 3. Kiến trúc Resource Monitor

Parent tạo ResourceMonitor theo branch/seed/attempt_id/configuration_hash/phase, rồi gọi
execute_process(..., monitor=monitor). Monitor.begin ghi wall/monotonic boundary trước
Popen; start bind PID ngay sau spawn, mở backends lazy và lấy sample đầu. Executor chờ
child theo interval, lấy thêm samples khi child còn chạy. Child stdout/stderr đi thẳng
vào file nên sampling không dùng/chặn PIPE logs.

Không tạo thread/process monitor riêng; vòng chờ parent thực hiện lấy mẫu đồng thời
với worker subprocess. finish đóng NVML, tổng hợp status và lưu JSON atomic kể cả worker
nonzero exit/timeout/KeyboardInterrupt/launch failure. Cleanup đặt trong finally. Không
có background monitor để bỏ lại sau return.

Samples được giữ trong memory tới finish; hard-kill parent/mất máy có thể mất evidence
chưa flush, khác với failure/timeout/interrupt thông thường đã test. Durable sampling
giữa phiên và hard-kill recovery thuộc acceptance Phase 5, không tuyên bố đã giải quyết.

## 4. Phương pháp đo RAM, VRAM và duration

### RAM

PsutilBackend bind PID + create_time, khám phá recursive descendants và giữ identity
của descendants đã biết kể cả khi reparented. Mỗi sample đọc RSS từng PID còn sống rồi
cộng tổng tại sample; peak là max các tổng. Không cộng peak riêng ở thời điểm khác nhau,
không dùng system-used/available RAM làm RAM run. Module không thu system RAM phụ.

Fresh Process objects và creation times được đối chiếu để tránh cached PID identity.
PID reuse bị loại và ghi error; AccessDenied không biến thành0. NoSuchProcess ghi notice
và không dùng PID đó; sample không còn process hợp lệ có RSS=null. Khám phá process tree
không phải snapshot kernel atomic: process quá ngắn giữa samples có thể bị bỏ lỡ.

### VRAM

NvmlBackend dùng UUID/name/index inventory và đúng selected device. Hai APIs compute và
graphics trả per-process usedGpuMemory; chỉ giữ PID thuộc cây run, dedup bằng PID với
max của hai báo cáo, không cộng trùng. Không đọc tổng bộ nhớ device làm resource run.
Psutil identity được kiểm lại sau GPU query để giảm rủi ro PID exit/reuse trong sample.

Mapping không giả định CUDA logical ordinal bằng NVML index. CUDA_VISIBLE_DEVICES dạng
UUID/prefix duy nhất map qua inventory. Numeric hoặc unset visibility yêu cầu bảng
CUDA ordinal→UUID đã xác minh riêng, tính đến CUDA_DEVICE_ORDER; không suy ra từ index.
Expected UUID phải khớp. Finalizer còn yêu cầu quan sát được GPU PID thuộc run và UUID
trong final eval envelope trùng monitor/config. GPU phases phải giống nhau.

Empty/invalid/ambiguous mapping, thiếu NVML, permission/API failure hoặc sentinel memory
unavailable được ghi null + reason. Partial peaks vẫn giữ để điều tra nhưng status
unavailable chặn success. Giá trị0 chỉ hợp lệ khi query thành công thực sự trả0; toàn bộ
queries không quan sát GPU PID vẫn không đủ bằng chứng finalization. MIG bị chặn; MPS,
container PID namespaces và multi-GPU attribution chưa acceptance. Không có PyTorch
allocated/reserved metric phụ ở phase này.

### Thời gian

Elapsed dùng time.monotonic, không trừ wall timestamps. Mỗi phase có started/finished
timestamp ISO8601 timezone, monotonic boundaries và duration riêng.

**Đề xuất chưa được nhóm duyệt cho run thật**:

`duration_sec = train_duration_sec + eval_duration_sec`

Hai process phases được thực hiện riêng, gồm load/guards/execution và overhead ở executor
boundary (spawn, monitor initialization/sampling, reaping/cleanup), bỏ khoảng chờ giữa
phases. Nếu yêu cầu chỉ tính đúng lifetime OS process hoặc loại overhead monitor thì phải
chốt lại policy trước run thật; không gọi phép đo hiện tại là GPU kernel time.

## 5. Đơn vị và sampling limitations

- RSS/VRAM bytes chia 2**20 thành MiB; samples giữ raw bytes và per-PID maps.
- Interval configurable, đề xuất default1 giây; không coi interval đã được duyệt.
- Peak là sampled peak, có thể thấp hơn peak tức thời. Shared pages có thể bị đếm trùng
  trong tổng RSS; các OS/process queries cũng không đồng thời tuyệt đối.
- APIs compute/graphics được query tuần tự, dedup bằng max tránh tính hai lần cùng app.
- Across phases: peak RAM/VRAM = max(train peak, eval peak), không cộng; duration cộng.
- Backend native calls đồng bộ có thể làm trễ sample/timeout nếu driver/OS chậm hoặc
  treo. Không có watchdog riêng cho ioctl; phải acceptance trên máy mục tiêu.
- Monitor không import torch/bce, không đọc/sửa model state hoặc RNG.

## 6. API public

| API | Vai trò |
|---|---|
| config.monitor_config(value) | Validate optional monitor policy, interval, UUID, required evidence |
| monitor.PsutilBackend(api=None) | Lazy psutil hoặc injected API; bind/sample/same_process |
| monitor.resolve_gpu(...) | Resolve logical visibility sang NVML identity, không đoán ordinal table |
| monitor.NvmlBackend(...) | Lazy pynvml hoặc injected API; open/sample/close |
| monitor.ResourceMonitor(identity, ...) | begin/start/sample/finish; evidence per phase |
| monitor.make_monitor(config, identity, output, env, ...) | Wiring backend thật, kind=MEASURED, không authorize execution |
| finalizer.validate_resources(payload, identity, policy) | Recompute sample totals/peaks, kiểm clocks/status/GPU/identity |
| finalizer.finalize_fixture(...) | Strict fixture finalization hoặc giữ train_complete |
| finalizer.validate_finalized_artifacts(record, workspace) | Resume callback kiểm hashes bound artifacts |

ResourceMonitor output gồm identity, kind, root_pid, resource_method, duration_policy,
monitor_interval_sec, monitor_samples, samples, GPU UUID/name/index, errors/notices,
measurement_status, peaks, timestamps/monotonic boundaries, duration và process outcome.
Error là sticky trong phase: một khoảng bị denied/missing không được biến thành complete
chỉ vì sample sau thành công. Expected normal process exits là notices.

## 7. Tích hợp subprocess executor

execute_process giữ API cũ, thêm optional monitor. Không thay argv, env, attempt identity,
stdout/stderr path, source verification, mock isolation hoặc process cleanup strategy.
Timeout lấy deadline monotonic; mỗi wait tối đa interval hoặc time còn lại. Cleanup
POSIX process group/Windows taskkill của Phase 2 được tái sử dụng, không thêm Windows
Job Objects hoặc tuyên bố kiểm soát mọi escaped descendant.

launch_fixture_worker nhận monitor_factory(identity, resource_path), gắn phase=train,
lưu train_resources.json trong attempt riêng và trả resource_evidence_path. Nếu không
truyền factory thì giữ behavior Phase 3; finalizer Phase 4 sẽ không chấp nhận thiếu evidence.
Phase final_eval dùng cùng execute_process/monitor interface, chưa triển khai real evaluator.

Worker completion thêm worker_pid. Finalizer kiểm root_pid của train và eval tương ứng
completion/envelope, ngoài seed/branch/attempt/config/phase. Không lấy evidence attempt
khác kể cả khi scalar resources có vẻ hợp lệ.

## 8. Finalizer và điều kiện success

finalize_fixture chỉ nhận request MOCK_PHASE3, approval_scope=fixture-only và fake source
repo ngoài repo thật. policies.finalize cùng resource/duration policies đều phải là
approved-fixture. Marker này không chứng minh scientific approval và không mở real mode.

Các điều kiện trước success:

1. Persisted completion đúng identity, train_complete, exit0 và bảy guard PASS.
2. Preflight source/config/environment/train hash/cache/actual splits và FP hợp lệ,
   repo_head trùng expected provenance, threads2 và actual batch evidence có thật trong fixture.
3. Load-only events khớp guard, model parameter count và config đúng branch.
4. Checkpoint nằm trong attempt, tên best_auprc_model.bin, SHA256, exact state keys/shapes,
   config/provenance và persisted selection lock cùng khớp.
5. Final eval envelope đúng source/config/identity/GPU/checkpoint, split=test, radius18.0/k7.
6. Raw evaluator result có pooled AUPRC và đủ protein labels/probabilities; tái sử dụng
   validate_predictions đối chiếu full-precision AP và label manifest, không dùng validation
   AUPRC, best MCC metric hoặc trung bình per-protein pr_auc.
7. Hai phase có resource evidence complete/errors rỗng, successful process outcomes,
   correct PID/identity/GPU, samples và monotonic duration. Recompute peaks từ per-PID totals.
8. Validate đủ28 fields hiện tại trước ResultManager.save_success; không placeholder.

Chưa có final eval path: trả train_complete/canonical_success=False, không ghi success.
Evidence sai/mất: raise, không ghi đè result cũ; parent có thể dùng save_void/collect theo
policy cũ. Không tự retry hoặc xóa evidence. Resource bundle chứa hai phase và hashes
source files; resume callback kiểm checkpoint/predictions/completion/bundle không đổi.
Callback không phải một full runtime re-execution; trusted workspace/provenance cần được
giữ giữa phiên. Không chống được người có quyền sửa đồng thời cả artifacts lẫn metadata.

Entry artifact_validator.canonical_success cũ vẫn khóa để giữ contract Phase 3. Đường mới
là finalize_fixture; không có production finalizer public nào ghi success thật ở Phase 4.
Resource kind=MEASURED từ backend thật cũng bị fixture finalizer từ chối.

## 9. Schema và configuration cập nhật

28 fields success giữ nguyên, collector không sửa. Config thêm optional monitor để vẫn
đọc được cấu hình cũ; example có interval_sec=1.0, resource_policy/duration_policy=proposal,
gpu_uuid=null, required=[ram,vram,duration]. Không tự duyệt UUID/policy hoặc điền N.

Record Phase 4 bổ sung artifact_kind, attempt/config identity, monitor interval/count/method,
gpu_uuid, train/eval duration, duration policy, start/finish timestamp, resource evidence
path/hash, completion path/hash và predictions hash. Chi tiết ở RESULT_SCHEMA.md. Fields
bổ sung là bắt buộc trong đường finalizer; legacy ResultManager vẫn nhận schema Phase 1/2
để regression/collector tương thích. ResultManager không tự kiểm nội dung file bằng đường dẫn.

## 10. Kết quả unit tests thực tế — ĐO ĐƯỢC

Local Windows, Python3.11.0; không cài thêm dependency.

```powershell
python -B -m unittest discover -s tests -p 'test_*.py' -q
```

**217 PASS / 0 FAIL / 0 ERROR / 0 SKIP**, 71,121 giây, exit0, OK ở lượt cuối.

| Nhóm | Tests | Kết quả |
|---|---:|---|
| Phase 1–3 giữ nguyên | 158 | PASS |
| test_monitor.py: backend, mapping, clocks, lifecycle, launcher | 27 | PASS |
| test_finalizer.py: evidence/artifacts/approval/storage/resume | 32 | PASS |

Bao phủ đủ30 nhóm yêu cầu: single/tree RSS, same-time peaks, exit/denied/reuse,
per-PID VRAM/foreign PID/dedup/mapping/unavailable/null; monotonic/interval;
normal/failure/timeout/interrupt/launcherror cleanup; no samples; wrong attempt/seed/branch/
phase/PID/config; train_complete pending; missing eval/hash/guard/resource; valid fixture;
MOCK isolation; collector/resume; real lock. Thêm cache/source/label/measurement-policy
và peak fabrication checks. Lượt regression trước212 tests cũng PASS; chỉ báo số cuối217.

CPU subprocess lifecycle tests thực sự spawn stdlib children nhưng backends resource
của unit tests là giả. Đây là kết quả kiểm phần mềm, không phải benchmark RoBep.

## 11. Mock, CPU smoke và GPU chưa xác minh

**ĐO ĐƯỢC LOCAL CPU SMOKE:** psutil7.2.2 có sẵn; pynvml không có. Đã chạy stdlib subprocess
cấp phát bytearray8 MiB và sleep0.5 giây trong TemporaryDirectory, không model/data/GPU.
Evidence in từ monitor:

```json
{
  "kind": "CPU_SMOKE",
  "monitor_samples": 9,
  "peak_ram_mib": 18.73828125,
  "peak_vram_mib": null,
  "duration_sec": 1.8910000000032596,
  "measurement_status": "unavailable"
}
```

Process exit0, monitor.closed=True. Duration gồm startup/monitor/executor overhead, không
chỉ sleep0.5s. Errors ghi NVML backend/mapping unavailable và no valid VRAM sample.
Đây là sampled RSS của workload CPU nhỏ, không phải RAM của mô hình hoặc số liệu thay thế
cho run thật. Temp files đã được dọn; không ghi smoke vào runs.jsonl chính thức.

**MOCK:** tất cả GPU API/mapping/VRAM tests và finalization fixtures là synthetic,
được đánh dấu MOCK_PHASE4. Những số ấy chỉ dùng kiểm logic sum/max/provenance.

**CHƯA XÁC MINH:** NVML thật, WDDM/Linux driver differences, actual CUDA ordinal mapping,
GPU process memory, Kaggle PID namespaces, missing process APIs/permission/driver stalls,
thời gian/overhead monitor trên training workload, persistence giữa phiên. Không có GPU
runtime acceptance hoặc phép đo VRAM thật trong phase này.

## 12. Checklist đối chiếu BRIEF

- [x] Giữ30 run/15 seed×2 branches, flags/env và thiết kế khoa học.
- [x] Resource measurements theo run process tree, không lấy RAM/GPU toàn hệ thống.
- [x] Sampled peaks, MiB, duration boundaries và proposal policy ghi rõ.
- [x] Worker guards/artifacts/identity kiểm trước fixture success, no fake missing=0.
- [x] Tái sử dụng ResultManager/collector; giữ train_complete pending, void/evidence/retry.
- [x] Tests isolated; không lấy test metrics từ log cũ hoặc validation.
- [x] Real locked, N/manifests/policies unresolved giữ nguyên.
- [ ] Kaggle actual monitoring/FP/environment/mapping acceptance.
- [ ] Scientific approvals và bàn giao chạy thật theo phase sau.

## 13. Blocker trước real execution

Scientific manifest N/subset/train/test/cache/hash/FP/versions/patch provenance, runtime
hooks và test evaluation policy vẫn cần được duyệt. Resource/duration definitions cũng
chưa approved cho run thật. GPU mapping cần actual device evidence, không suy từ index.

Chưa có pynvml local để kiểm backend thật; không cài tự động. RoBepAdapter và real CLI
vẫn từ chối. Fixture approval tokens không dùng cho production. Real data paths/artifact
mounts/monitor persistence/atomic snapshot trust và process cleanup trên Kaggle chưa
acceptance. Không tự tháo khóa sau khi tests PASS.

## 14. Công việc Phase 5 và hướng dẫn ngắn Kaggle Phase 5/6

Chỉ chuẩn bị quy trình, **không thực hiện trên Kaggle trong Phase 4**:

1. Kiểm dependency có sẵn bằng importlib.metadata.version('psutil') và
   version('nvidia-ml-py'); kiểm import psutil/pynvml. Nếu thiếu, dừng và dùng quy trình
   môi trường đã được duyệt; không tự nâng/hạ packages của experiment.
2. Kiểm NVML read-only: nvmlInit, inventory UUID/name/PCI bus, compute/graphics process
   lists, nvmlShutdown trong finally. Kiểm sentinel/permission/NotSupported, không chỉ
   thấy tên GPU là coi VRAM measurement thành công.
3. Đối chiếu CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER, logical device của worker với UUID
   từ CUDA runtime probe riêng và NVML inventory. Numeric IDs cần verified ordinal table.
   Không dùng nvidia-smi index làm CUDA ordinal mặc định; ưu tiên full UUID khi policy cho phép.
4. Trước data dự án, dùng workload CPU nhỏ và một GPU allocation workload nhỏ đã được
   cho phép; kiểm PID/UUID, descendant attribution, zero/unavailable và cleanup. Ghi
   evidence thật riêng, không relabel thành MOCK hoặc ghi fake experiment result.
5. Dùng shutil.disk_usage(workspace).free để kiểm disk; dự trù cache/checkpoints/logs/
   prediction arrays/evidence/history. Chốt retention policy trước xóa; không tự xóa.
6. Chốt nơi lưu bền đã được nhóm chọn; lưu config/manifests, source/tooling hashes,
   per-attempt request/completion/state/log, selected checkpoints/locks, eval/resource
   evidence, run JSON và history. Kiểm checksum sau restore ở phiên khác.
7. Resume: verify source/config/environment/GPU mapping lại, scan ResultManager,
   validate_finalized_artifacts trước skip success; train_complete không phải success;
   missing/corrupt evidence phải dừng điều tra. Retry void explicit, không resume giữa
   epoch bằng finetune. Không tự xóa stale locks khi chưa xác minh process cũ đã chết.

Không triển khai storage service, exporter hay monitoring dashboard. Persistence Kaggle
chỉ được xác nhận sau kiểm restore thực tế; tại thời điểm này **chưa xác minh**.

Tham chiếu API chính thức đã tra cứu để thiết kế backend:

- [psutil API](https://psutil.io/api/) và [FAQ PID reuse](https://psutil.io/faq/).
- [NVML device/process queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html).
- [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).
- [NVIDIA SMI: per-process memory/WDDM](https://docs.nvidia.com/deploy/nvidia-smi/).

Tài liệu API không thay thế verification trên driver/container/Kaggle thực tế.

## 15. Xác nhận source ghim và Git

verify_source('.') đã PASS trên repo thật:

- Source SHA: aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3.
- HEAD: 611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb.
- Không source diff hoặc untracked source so với audit; không checkout/patch source.

git diff --exit-code HEAD -- src/ main.py plan.md CLAUDE.md results/collect.py .gitignore
không có thay đổi. Git status rỗng vì tooling bị `.gitignore:1:*` ignore; đã kiểm riêng
file tồn tại và git check-ignore -v cho file tạo/sửa, kể cả báo cáo. results/runs và
results/runs.jsonl chính thức vẫn không tồn tại. Không commit/stage/sửa .gitignore.

Dừng sau Phase 4. Không triển khai Phase 5, không train/eval thật và không mở real execution.
