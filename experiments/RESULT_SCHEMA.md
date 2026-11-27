# Result schema — Phase 1, cập nhật JSONL ở Phase 2

## Bổ sung Phase 4: resources và fixture finalization

Giữ nguyên 28 fields success hiện tại. `finalizer.finalize_fixture()` là đường mới tạo
record đúng schema **chỉ trong workspace MOCK ngoài repo**; không mở real execution.
Các đoạn Phase 3 bên dưới mô tả giới hạn của entry/helper Phase 3, không thay thế API mới.

Finalizer yêu cầu train completion có bảy guard PASS, source/config/environment/FP đúng,
checkpoint + selection lock + exact keys/shapes hợp lệ, final eval đúng test/best AUPRC/k7/r18,
full-precision predictions khớp pooled AP và label manifest, cùng evidence tài nguyên
train/final_eval. Mỗi evidence gắn seed/branch/attempt/config/phase và root PID tương ứng.
Thiếu final eval → giữ train_complete; thiếu phép đo → từ chối success, không điền 0.

`peak_ram_mib`: max của tổng RSS worker + descendants tại từng sample, chia 2**20;
shared memory có thể bị đếm trùng. `peak_vram_mib`: max tổng VRAM của PID thuộc run,
NVML compute/graphics dedup bằng PID; không lấy tổng GPU. Nếu hai phase riêng: peak
toàn run = max(peak train, peak eval), không cộng. Các giá trị là sampled peak.

`duration_sec`: **đề xuất chưa duyệt cho run thật** = train process duration + final eval
process duration đo monotonic, gồm load/guard/monitor startup và cleanup ở process
boundary, không bao gồm khoảng chờ giữa phases. Wall timestamps ISO8601 có timezone,
không dùng hiệu wall-clock tính elapsed. Cần chốt overhead/phase boundary ở acceptance.

Extra fields bắt buộc cho record do finalizer Phase 4 tạo (legacy validator không tự ép
chúng lên mọi record Phase 1/2):

| Field | Nội dung |
|---|---|
| artifact_kind | MOCK_PHASE4; không được coi là kết quả mô hình |
| attempt_id, configuration_hash | Identity và digest config |
| monitor_interval_sec, monitor_samples | Positive interval, tổng số sample hai phases |
| resource_method | sampled-process-tree-rss+nvml-per-pid-v1 |
| gpu_uuid | GPU vật lý đã đối chiếu mapping và PID observations |
| train_duration_sec, eval_duration_sec, duration_policy | Duration riêng và phương pháp |
| started_timestamp, finished_timestamp | Boundaries hai phase; timestamp legacy = eval finish |
| resource_evidence_path, resource_evidence_hash | Bundle JSON hai phase và SHA256 |
| completion_path, completion_hash | Train completion và SHA256 |
| protein_predictions_hash | SHA256 final eval artifact; path legacy chứa envelope và result arrays |

Resource evidence gồm samples với elapsed/bytes/per-PID/creation-time identity, GPU
name/UUID/index, errors/notices, process outcome, monotonic/wall boundaries và status.
Missing/unavailable = null + reason; valid zero chỉ khi API thực sự trả số 0. Finalizer
còn yêu cầu có worker/descendant GPU PID đã quan sát được, vì toàn bộ samples rỗng
không chứng minh worker chạy trên GPU đã chọn. Errors là sticky: partial peaks vẫn giữ
để điều tra nhưng không dùng tạo success.

`validate_finalized_artifacts(record, workspace)` là callback resume kiểm lại hashes
checkpoint, final eval, completion, resource bundle. Collector giữ nguyên và chấp nhận
extra fields; `require_report()` vẫn đòi đúng30 consistent successes. API ResultManager
vẫn là schema/storage; caller phải đi qua finalizer để chứng minh artifacts, không gọi
save_success trực tiếp với số đo chưa kiểm.

## Bổ sung Phase 3: completion không phải success

Worker Phase 3 trả payload riêng `kind=MOCK_PHASE3`, `phase=failed|train_complete`,
run identity, configuration hash, preflight và bảy guard evidence. Mỗi guard có
`name/status/expected/observed/evidence/failure_reason`; UNVERIFIED không được tính PASS.

`record_fixture_completion()` chỉ ghi void khi lỗi và giữ train_complete ở trạng thái
pending. Không map validation metric sang test AUPRC, không điền duration/RAM/VRAM=0.
`canonical_success()` luôn bị khóa cho tới monitor/acceptance Phase 4/5. ResultManager
vẫn giữ API schema/storage Phase 1/2; nó không tự kiểm chứng nội dung checkpoint từ
chuỗi đường dẫn. Mọi tích hợp success thật sau này phải đi qua runtime evidence,
checkpoint/final-eval artifact validators và số đo monitor thực trước `save_success()`.

Artifact validator lấy `probability_metrics.auprc` từ evaluator và đối chiếu pooled
average precision với toàn bộ label/probability arrays; giữ float nguyên độ chính xác
JSON, không dùng log làm tròn hoặc trung bình `protein_results[*].pr_auc`.
Checkpoint selection sidecar khóa SHA256/provenance/config sau fake train; final eval
fixture phải đối chiếu sidecar và hash trước/sau. Đây không phải khóa filesystem bất biến.

Ngày: 2026-11-25. Đây là **schema đề xuất để bàn giao cho người C**, chưa phải xác nhận mọi thông số thí nghiệm đã được trưởng nhóm chốt. Module chỉ dùng standard library, không import model, train hoặc eval.

## 1. Phân biệt hai fingerprint

- `split_fp`: fingerprint **tham chiếu** seed 0 từ danh sách train cấu hình theo `prepare_run.py:208-230`; invariant toàn thí nghiệm.
- `val_split_fp`: fingerprint protein validation **thực tế sau nạp/lọc cache**, ứng với seed của run. Hai nhánh cùng seed phải bằng nhau; các seed khác nhau được phép khác nhau.

Quy ước tách hai trường này cần trưởng nhóm/người C xác nhận trước run thật. Không dùng hash của `test_hashseed.py` trên khóa giả làm actual fingerprint. Phase 1 nhận các hash từ caller/manifest, không tính fingerprint từ dataset.

## 2. Record thành công

Giữ nguyên 14 trường legacy; tất cả trường bổ sung dưới đây cũng **bắt buộc đối với success trong schema Phase 1**. Không tự điền default cho số liệu chưa đo hoặc chưa chốt. Record cũ chỉ có 14 trường sẽ bị từ chối; không tự nâng cấp bằng dữ liệu giả.

| Field | Kiểu / đơn vị | Ý nghĩa và kiểm tra |
|---|---|---|
| commit_sha | string, 40 lowercase hex | SHA source được chốt; phải lấy từ manifest |
| seed | integer 0..14 | Không nhận bool, float hoặc string |
| branch | string `base` / `bigru` | Tên nhánh thí nghiệm |
| auprc | number, [0,1] | Full precision pooled residue-level AP từ best AUPRC checkpoint; hữu hạn |
| split_fp | string, 12 lowercase hex | Fingerprint tham chiếu ở mục 1 |
| train_hash | string, 12 lowercase hex | Hash danh sách train theo thuật toán chuẩn bị dữ liệu |
| patch_hash | string, 12 lowercase hex | Hash lịch sử từ manifest đã được duyệt; module chỉ kiểm format/equality |
| n_params | integer | Base 4.758.039; BiGRU 5.725.239 |
| python_version | string `major.minor.patch` | Phiên bản runtime run; module không ép một patch version cụ thể |
| n_antigens | integer >0 | Số antigen cấu hình; không mặc định hoặc hard-code 250 |
| duration_sec | number, giây | Hữu hạn, không âm; phase nào được tính phải chốt trước chạy |
| ran_parallel | boolean | Thực tế có chạy song song hay không |
| gpu_name | nonempty string | Tên GPU của run |
| timestamp | ISO8601 string có timezone | Ví dụ dạng `YYYY-MM-DDTHH:MM:SS+07:00`; chấp nhận Z và fractional seconds |

Trường bổ sung bắt buộc:

| Field | Kiểu / đơn vị | Ý nghĩa và kiểm tra |
|---|---|---|
| status | string `success` | Chỉ khi run thực hoàn tất và có AUPRC thật |
| val_split_fp | string, 12 lowercase hex | Actual validation fingerprint theo seed |
| peak_ram_mib | number, MiB (2^20 bytes) | Peak RAM; hữu hạn, không âm, không nhận bool/null |
| peak_vram_mib | number, MiB | Peak VRAM; cùng quy tắc RAM |
| cpu_threads | integer, chính xác 2 | Số torch CPU threads thực tế |
| torch_version | nonempty string | Giữ cả suffix như `+cu130`; không parse PEP440 bằng dependency ngoài |
| torch_geometric_version | nonempty string | Phiên bản PyG |
| esm_version | nonempty string | Phiên bản esm |
| checkpoint_path | nonempty string | Đường dẫn checkpoint đã chọn |
| checkpoint_hash | string, 64 lowercase hex | Đề xuất full SHA256 bytes checkpoint |
| protein_predictions_path | nonempty string | Artifact nhãn/xác suất theo protein phục vụ bootstrap |
| log_path | nonempty string | Log của attempt |
| repo_head | string, 40 lowercase hex | HEAD thực tế, có thể khác commit_sha nếu chỉ thêm tài liệu/scripts |
| runner_hash | string, 64 lowercase hex | Đề xuất full SHA256 của runner artifact/manifest đã chốt |

Hash formats 12/40 tương thích tài liệu hiện có; checkpoint_hash/runner_hash 64 là quy ước mới đề xuất. **Thuật toán tạo patch_hash tham chiếu chưa được xác minh**; match chuỗi không chứng minh hash có đúng provenance. Không viết hằng số tham chiếu vào module. Caller có thể cung cấp `expected` để so exact field/type với manifest.

Các số đo 0 hợp lệ về schema nhưng không được dùng thay số liệu thiếu. Không đo được peak thì chưa được lưu success theo schema này; lưu state ngoài runs hoặc void với lý do. Phase 2 phải chốt phương pháp sampled RSS/VRAM, tần suất lấy mẫu, và có thể bổ sung `resource_method`, `monitor_interval_sec` để diễn giải đúng peak.

Extra fields được giữ lại nếu JSON-serializable và không chứa NaN/Infinity, kể cả nested. Các extra field chưa có validation ngữ nghĩa. Không tự quyết định bất biến mới ngoài yêu cầu collector; nếu muốn khóa phiên bản thư viện, runner_hash, ran_parallel..., truyền chúng trong `expected`.

**Giới hạn Phase 1:** không mở checkpoint/log/prediction, không recompute hashes artifact, không chứng minh đã train hoặc metric đúng. Validation là structural và consistency. Phase 2 chịu trách nhiệm evidence tại runtime. Path tương đối được quy ước tính từ repository root, không từ cwd; nên dùng path tương đối portable khi bàn giao. Module chỉ kiểm chuỗi không rỗng.

## 3. Tên file và trạng thái void

Filename được tạo bởi `run_filename(branch, seed)`: `base_seed00.json` hoặc `bigru_seed00.json`, đến seed14. Một success canonical cho một key `(branch,seed)` trong `<results_dir>/runs/`.

Void tối thiểu tương thích collector:

```json
{"status": "void", "void_reason": "MOCK — ví dụ lỗi, không phải run thật"}
```

Identity của minimal void nằm ở filename. `save_void` tự thêm branch/seed và nhận metadata tùy chọn như attempt_id/log_path. Void phải có reason không rỗng và **không được có auprc**, kể cả 0. Nếu có branch/seed trong metadata thì cần đủ cả hai, đúng type/range/filename. Các metadata khác của void là thông tin kiểm toán JSON tự do, không phải một success được xác minh.

Không ghi pending/running records vào runs: lưu ở state directory ngoài phạm vi Phase 1. Void vẫn thuộc pending cho resume, không được dùng trong báo cáo đủ 30.

## 4. Lưu atomic, xung đột và lịch sử

- Temporary file cùng directory, flush + fsync, os.replace; fsync directory thêm trên POSIX. `allow_nan=False`.
- File success hiện có cùng nội dung: idempotent, không ghi lại. Khác nội dung: ConflictError, giữ nguyên bằng chứng.
- File hỏng: ConflictError; không tự sửa/ghi đè.
- Void khác nội dung: mặc định ConflictError. Để chuyển void thành success, gọi `save_success(record, replace_void=True)`: lưu bytes cũ atomic vào `history/<filename>.<uuid>.archive` **trước** khi replace canonical. Phase 2 thêm cùng tùy chọn `replace_void=True` cho `save_void` để retry thất bại vẫn lưu evidence mới và archive void cũ.
- Không xóa lịch sử void. Mỗi failure attempt lưu artifacts ngoài canonical; replacement void phải explicit. Result Manager không tự chạy retry loop.
- Mutation làm thu hồi JSONL cũ bằng cách archive rồi xóa bản published; dữ liệu nguồn JSON từng run được giữ.
- Lock `.result_manager.lock` bằng O_EXCL ngăn writers cùng dùng API tranh chấp. Không tự gỡ stale lock: xác minh process cũ đã chết rồi mới phục hồi thủ công. Không bảo đảm chống writer ngoài API sửa file đồng thời.
- Atomic file không bảo vệ việc mất cả ổ/phiên Kaggle. Persistence giữa phiên thuộc Phase 2.

## 5. Tiến độ, resume và đủ 30

`scan()` trả `Progress`:

- `completed`: dict `(branch,seed) -> success` hợp lệ, tên đúng, không duplicate/conflict.
- `voided`: void records hợp lệ.
- `invalid_files`: tên file -> lỗi parse/schema/name/manifest.
- `conflicts`: duplicate key, invariant hoặc actual fingerprint theo cặp khác nhau.
- `pending`: tất cả 30 keys trừ completed; bao gồm missing/void/invalid/conflicted.
- `complete`: đúng đủ 30 keys success, không void/invalid/conflicts.

Invariant kế thừa collector: commit_sha, split_fp, train_hash, patch_hash, python_version, n_antigens. Khi chúng xung đột, loại toàn bộ success khỏi completed để không chọn tùy tiện phía “đúng”. Khi val_split_fp khác trong cùng seed, loại cả cặp đó. Duplicate loại identity bị lặp, kể cả bản sao mang filename sai. File hỏng khác không khiến một success độc lập tự biến thành void, nhưng vẫn chặn complete và collect chính thức.

`expected_val_splits={seed: fingerprint}` có thể khóa actual fingerprint theo manifest. Không bắt buộc map có đủ 15 seed ở Phase 1; Phase 2 cần quyết định manifest đầy đủ. Không coi scan success là bằng chứng artifacts tồn tại.

## 6. Tích hợp collector

`collect(collector_path)` gọi **bản sao nguyên bytes** của collector hiện có bằng subprocess, với validated successes trong TemporaryDirectory. Không sửa `results/collect.py`, không import `main()` của collector lặp lại trong cùng process.

| CollectionResult.state | Ý nghĩa | report_path |
|---|---|---|
| incomplete | Chưa có success; publish snapshot rỗng nếu không có dữ liệu lỗi | None |
| partial | Có success hợp lệ nhưng chưa đủ 30; publish snapshot atomic sau mỗi run | None |
| data_error | Source records invalid/conflicting hoặc bị đổi giữa snapshot | None |
| collector_error | Script/call/timeout lỗi hoặc JSONL khác snapshot | None |
| complete | Đủ 30, collector thành công, JSONL khớp snapshot strict | Path tới published runs.jsonl |

Raw returncode/stdout/stderr được giữ. Exit 1 chỉ được chấp nhận là partial nếu independent state có cặp thiếu, không có dữ liệu lỗi và output vẫn khớp snapshot. Exit 0 với một cặp vẫn partial. Không có successes thì không cần gọi collector (returncode=None). `snapshot_path` trỏ tới snapshot tiến độ cả partial/complete (hoặc rỗng); `report_path` chỉ có khi complete.

**Điều chỉnh Phase 2 theo BRIEF 2.1:** JSONL partial hợp lệ được publish atomic tại `<results_dir>/runs.jsonl` sau mỗi lần collect, không đợi cuối thí nghiệm. File này là snapshot tiến độ, chưa phải báo cáo đủ 15 cặp. JSON canonical vẫn là nguồn resume. Không publish khi có invalid records, invariant conflict hoặc output collector lệch snapshot. `require_report()` bắt buộc gọi ngay trước sử dụng chính thức: scan lại đủ 30 và so từng record JSONL với source, từ chối partial/stale/tampered output. Quy tắc này thay phần “chỉ publish khi đủ 30” của báo cáo Phase 1 lịch sử.

## 7. Prediction artifact cho người C

`protein_predictions_path` nên trỏ đến JSON artifact hoặc CSV sẵn có của evaluator (`results.py:120-139,320-323`). JSON đề xuất:

```json
{
  "schema_version": 1,
  "artifact_kind": "MOCK",
  "seed": 0,
  "branch": "base",
  "proteins": [
    {"pdb_id": "MOCK", "chain_id": "A", "true_epitopes": [0, 1],
     "predicted_probabilities": [0.1, 0.8], "residue_index": [1, 2]}
  ]
}
```

**MOCK minh họa, không phải kết quả thực nghiệm.** `residue_index` tùy chọn; evaluator CSV hiện không có trường này. Nhãn/xác suất phải cùng thứ tự/length từng protein; không trùng ID. Đánh giá cuối cần đủ test IDs được chốt và labels giống nhau giữa nhánh/seed. Với CSV, parse text arrays bằng JSON hoặc ast.literal_eval, không eval. Bootstrap dùng arrays để tính lại pooled `average_precision_score`, không trung bình `pr_auc` từng protein. Phase 1 chưa validate nội dung artifact; người C không dùng schema record thay cho kiểm tra arrays.

## 8. Ví dụ API — MOCK, chỉ thư mục tạm

Record success dưới đây **hoàn toàn MOCK**; hash lặp ký tự chỉ để minh họa format, không phải provenance đã xác minh. Số antigen minh họa không phải quyết định N của nhóm.

```json
{
  "commit_sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "seed": 0,
  "branch": "base",
  "auprc": 0.25,
  "split_fp": "bbbbbbbbbbbb",
  "train_hash": "cccccccccccc",
  "patch_hash": "dddddddddddd",
  "n_params": 4758039,
  "python_version": "3.13.16",
  "n_antigens": 321,
  "duration_sec": 12.5,
  "ran_parallel": false,
  "gpu_name": "MOCK GPU",
  "timestamp": "2026-11-25T12:00:00+07:00",
  "status": "success",
  "val_split_fp": "000000000000",
  "peak_ram_mib": 12.0,
  "peak_vram_mib": 3.0,
  "cpu_threads": 2,
  "torch_version": "MOCK",
  "torch_geometric_version": "MOCK",
  "esm_version": "MOCK",
  "checkpoint_path": "MOCK/checkpoint.bin",
  "checkpoint_hash": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "protein_predictions_path": "MOCK/proteins.json",
  "log_path": "MOCK/run.log",
  "repo_head": "ffffffffffffffffffffffffffffffffffffffff",
  "runner_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
}
```

```python
from tempfile import TemporaryDirectory
from experiments.result_manager import ResultManager, validate_run

# record phải đủ fields trong bảng; không tự điền giá trị chưa đo.
# Ví dụ MOCK đầy đủ nằm ở tests/test_result_manager.py::mock_record.
with TemporaryDirectory() as directory:
    manager = ResultManager(directory, expected=approved_mock_manifest)
    validate_run(mock_record, expected=approved_mock_manifest)
    manager.save_success(mock_record)
    progress = manager.scan()
    # Chỉ skip các keys trong progress.completed khi resume.
    outcome = manager.collect("results/collect.py")
    if outcome.state == "complete":
        report = manager.require_report()
```

`approved_mock_manifest` và `mock_record` là biến caller cung cấp, không hằng số thí nghiệm. Muốn kiểm giá trị thực phải nạp manifest đã chốt. Không chạy ví dụ MOCK với directory results thật.
