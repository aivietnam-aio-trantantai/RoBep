# Phase 6B — Smoke–Monitor integration fix

## Nguyên nhân và phạm vi

Trong quá trình rà soát sau bản vá UUID (`PHASE6B_UUID_FIX_REPORT.md`), một lỗi tích hợp giữa
`experiments/kaggle_smoke.py` và `experiments/monitor.py` đã được ghi nhận:

- `experiments/kaggle_smoke.py` truyền `identity={"phase": phase}` với `phase` là `"cpu"` hoặc `"gpu"`
  và sử dụng `ResourceMonitor`.
- `experiments/monitor.py` (`ResourceMonitor.__init__`) trước đó chỉ có một nhánh định danh khoa học,
  yêu cầu đủ 5 trường `{"branch", "seed", "attempt_id", "phase", "configuration_hash"}` và
  `phase in ("train", "final_eval")`, khiến smoke thất bại tại guard định danh trước khi chạy
  workload CPU/GPU.

Mục tiêu bản sửa này là tách định danh hạ tầng `INFRASTRUCTURE_SMOKE` mà không làm yếu guard
production, không bịa đặt các trường khoa học (`branch`, `seed`, `configuration_hash`), không
thay đổi UUID normalization hay cơ chế khóa production, và không tự chạy train/eval thật.

## Cách xử lý và file thay đổi

- `experiments/monitor.py` (`ResourceMonitor.__init__`, dòng 224–244): thêm nhánh riêng cho
  `kind == "INFRASTRUCTURE_SMOKE"` yêu cầu tập key chính xác `{"smoke_id", "phase"}` với
  `smoke_id` là chuỗi hex thường 32 ký tự và `phase in ("cpu", "gpu")`, đồng thời gán
  `duration_policy = "infrastructure-process-v1"`. Nhánh định danh khoa học/production
  (`branch in ("base", "bigru")`, `seed` trong `0..14`, `attempt_id`, `phase in ("train", "final_eval")`,
  `configuration_hash`, `DURATION_POLICY`) và các hàm chuẩn hóa/đối chiếu UUID giữ nguyên.
- `experiments/kaggle_smoke.py` (`smoke`, dòng 68–114): tạo `smoke_id = uuid.uuid4().hex` dùng
  chung cho hai pha `"cpu"` và `"gpu"`, truyền `identity={"smoke_id": report["smoke_id"], "phase": phase}`
  và `kind="INFRASTRUCTURE_SMOKE"`. Bổ sung tham số dependency injection (`prober`, `executor`,
  `monitor_factory`), đảm bảo fallback `monitor.finish(outcome)` trong `finally` nếu
  `monitor.begun and not monitor.closed`, kiểm tra `outcome.state == "exited"`,
  `outcome.returncode == 0`, `monitor.closed`, và đối chiếu lại evidence đã ghi trên đĩa
  (`kind == "INFRASTRUCTURE_SMOKE"`, đúng `smoke_id`/`phase`, `process_outcome`, `errors == []`,
  `measurement_status == "complete"`, `peak_ram_mib > 0`, và `peak_vram_mib > 0` cho pha `"gpu"`).
  `runtime_acceptance` giữ nguyên `False`.
- `experiments/finalizer.py` (dòng 48–55): không thay đổi; `_validate_resources` vẫn yêu cầu
  đúng `kind` (`"MOCK_PHASE4"` hoặc `"MEASURED"`), đúng identity khoa học và `DURATION_POLICY`,
  nên artifact `INFRASTRUCTURE_SMOKE` bị từ chối ở bước finalize chuẩn.
- `tests/test_smoke_monitor.py`: thêm 4 test cô lập dùng test doubles/DI kiểm tra:
  1. Tính nghiêm ngặt tách biệt giữa domain `INFRASTRUCTURE_SMOKE` và `MEASURED`/`MOCK_PHASE4`.
  2. Toàn bộ vòng đời điều phối CPU/GPU qua DI với 6 kịch bản (`success`, `nonzero`, `timeout`,
     `exception`, `backend_error`, `tampered_identity`) và dọn dẹp monitor/NVML idempotent.
  3. Lỗi ở `prober` không khởi tạo monitor hoặc chạy `executor`.
  4. `experiments/finalizer.py` từ chối resource mang `kind="INFRASTRUCTURE_SMOKE"` ngay cả khi
     chép kèm identity khoa học.
- `experiments/package_handoff.py` và `tests/test_production.py`: thêm `tests/test_smoke_monitor.py`
  và `PHASE6B_SMOKE_FIX_REPORT.md` vào allowlist đóng gói (`FILES`, tổng cộng 42 file bàn giao +
  `TOOLING_INVENTORY.json` = 43 entries) và cập nhật test kiểm tra inventory ZIP.

## Tests local (ĐO ĐƯỢC, chỉ DI/MOCK)

1. Kiểm tra có mục tiêu (`PHASE6B_SMOKE_TARGETED_2.log`):
   - Lệnh: `python -B -m unittest discover -s tests -p test_smoke_monitor.py -v`
   - Kết quả: **4 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`Ran 4 tests in 0.392s`, `OK`).
   - (Lần chạy đầu `PHASE6B_SMOKE_TARGETED.log` gặp 1 FAIL do thiết lập `attempt_id` trong test
     không khớp fixture finalizer khiến lỗi identity chạy trước lỗi domain; đã sửa kỳ vọng test
     trong `tests/test_smoke_monitor.py` mà không nới lỏng validator.)
2. Hồi quy toàn bộ test suite (`PHASE6B_SMOKE_REGRESSION.log`, `PHASE6B_SMOKE_REGRESSION.json`):
   - Lệnh: `python -B -m unittest discover -s tests -p test_*.py -v`
   - Kết quả: **245 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`Ran 245 tests in 290.194s`, `OK`, exit code `0`,
     `inputs_unchanged: true`, log SHA256 `865badf34f3d31358c7fdfabc718160ec4d982627247af2ca0662a97bb0706f2`).
   - Phân bổ theo file trong log: `test_experiment_runner` (43), `test_finalizer` (32), `test_gpu_uuid` (5),
     `test_monitor` (27), `test_pipeline` (9), `test_preflight` (22), `test_production` (10),
     `test_result_manager` (41), `test_smoke_monitor` (4), `test_worker` (52).
3. Kiểm tra đóng gói (`tests/test_production.py`):
   - Lệnh: `python -B -m unittest discover -s tests -p test_production.py -v`
   - Kết quả: **10 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`OK`, sau khi cập nhật `experiments/package_handoff.py`,
     `tests/test_production.py` và tạo báo cáo này; các module `monitor.py`, `kaggle_smoke.py`,
     `test_smoke_monitor.py` không thay đổi sau lượt hồi quy 245 tests ở trên).

**Lưu ý phạm vi chưa xác minh:** Không chạy GPU/NVML thật hay Kaggle smoke trên Linux trong phiên local;
các test trên chỉ dùng test doubles/DI trên Windows local và không chứng minh GPU smoke PASS trên Kaggle.

## Đóng gói và cập nhật Kaggle

- Archive: `RoBep_Experiment_Tooling.zip` (42 file bàn giao + `TOOLING_INVENTORY.json` = 43 entries).
- Sidecar checksum toàn ZIP: `RoBep_Experiment_Tooling.zip.sha256` (tránh ghi hash tự tham chiếu trong báo cáo này).
- Bản sao `TOOLING_INVENTORY.json` tại thư mục gốc repository khớp byte-for-byte với member trong ZIP.

Các bước kiểm tra khi chuyển sang Kaggle:
1. Kiểm checksum ZIP bằng `sha256sum -c RoBep_Experiment_Tooling.zip.sha256`.
2. Giải nén vào checkout RoBep đã kiểm source và đối chiếu SHA256 từng file theo `TOOLING_INVENTORY.json`.
3. Chạy test DI local trên môi trường đích:
   - `python -B -m unittest discover -s tests -p test_gpu_uuid.py -v`
   - `python -B -m unittest discover -s tests -p test_smoke_monitor.py -v`
4. Chạy lại smoke hạ tầng trên Kaggle với thư mục output mới (chưa từng thực thi ở bản sửa này):
   `python -B -m experiments.kaggle_smoke --output /kaggle/working/robep-infra-smoke-02`
5. Không mở khóa production, không sửa evidence fail thành PASS, và không chép artifact
   `INFRASTRUCTURE_SMOKE` vào `results/runs.jsonl`.

## Giới hạn và source audit

- Không sửa `src/`, `main.py`, `plan.md`, `CLAUDE.md`, `results/collect.py`, `.gitignore`, cấu hình mô hình,
  cơ chế khóa production hoặc các helper UUID.
- Không train/eval thật, không tải/dựng data hay cache, không cài đặt package, không `git commit`.
- `verify_source('.')` PASS: `source_sha` `aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3`,
  `repo_head` `611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb`.
- `git diff` trên các file được bảo vệ rỗng; `results/runs` và `results/runs.jsonl` không tồn tại.
