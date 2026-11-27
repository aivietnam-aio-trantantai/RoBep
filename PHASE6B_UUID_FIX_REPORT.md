# Phase 6B — CUDA UUID normalization fix

## Nguyên nhân và phạm vi

Theo bằng chứng người dùng gửi từ Kaggle: Python3.13.16, torch2.11.0+cu130, hai Tesla T4;
CUDA khả dụng nhưng properties.uuid trả chuỗi UUID không có GPU-. Smoke cũ kiểm tiền tố
trước khi đối chiếu NVML, từ chối UUID hợp lệ. E2E MOCK30/30 và resume skipped30/steps0,
inventory/source PASS trên Kaggle là kết quả **người dùng báo**, không phải lần chạy mới
do bản sửa này thực hiện.

## Cách xử lý và file thay đổi

- experiments/monitor.py: normalize_gpu_uuid kiểm full UUID hex 8-4-4-4-12; thêm GPU-
  nếu thiếu, chuẩn hóa hex lowercase. Nhận text/ASCII bytes/stdlib UUID, từ chối rỗng,
  None, sai type/format, partial UUID, MIG. match_cuda_uuids kiểm hai inventories không
  rỗng, không trùng sau chuẩn hóa và mọi CUDA UUID có trong NVML; giữ nguyên CUDA order.
  Bảng cuda_ordinal_uuids trong resolve_gpu dùng cùng chuẩn hóa/membership check.
- experiments/kaggle_smoke.py: lấy giá trị UUID API nguyên dạng, dùng helper đối chiếu
  với NVML; ghi hai inventories đã chuẩn hóa. Không biến None thành chuỗi, không fallback
  theo index; NVML shutdown vẫn trong finally khi đối chiếu thất bại.
- tests/test_gpu_uuid.py: tests normalizer, invalid/MIG, duplicates, mismatch, CUDA order,
  ordinal mapping và probe DI (không GPU) kiểm normalize/membership/NVML cleanup.
- tests/test_monitor.py: một test ordinal table dùng full UUID thay GPU-A/B giả để
  đáp ứng kiểm định UUID thực; giữ nguyên ý nghĩa đảo thứ tự CUDA/NVML.
- experiments/package_handoff.py: thêm test/report mới vào allowlist bàn giao.
- PHASE6B_UUID_FIX_REPORT.md: báo cáo này. ZIP/inventory/checksum được tạo lại cuối cùng.

Đã rà production.py, config.py, finalizer.py và các chỗ UUID khác. Production dùng UUID
đã chốt trong config, không đọc raw CUDA UUID; không sửa config đã duyệt hay digest của nó.
CUDA_VISIBLE_DEVICES dạng UUID prefix trong monitor là selector có chủ đích, phải match
duy nhất inventory; không phải UUID quan sát từ API và không bị đổi thành phép đoán index.
Numeric/unset visibility vẫn cần bảng CUDA ordinal→UUID riêng; MIG mode guard giữ nguyên.
Giá trị policy UUID tiếp tục phải khớp identity NVML được chọn. Không đổi production locks.

## Tests local

Lệnh: `python -B -m unittest discover -s tests -p 'test_*.py' -v`.
Kết quả: **241 PASS / 0 FAIL / 0 ERROR / 0 SKIP**, `Ran 241 tests in 288.030s`,
`OK`, exit0. Gồm236 tests cũ và5 tests UUID mới; full30 MOCK, resume/restore và
production locks đều PASS. Lượt riêng UUID5tests và monitor27tests cũng PASS.
Không chạy GPU smoke local, không import torch/NVML thật trong tests UUID.
DI PASS không chứng minh GPU workload PASS trên Kaggle.

## Đóng gói và cập nhật Kaggle

ZIP: RoBep_Experiment_Tooling.zip. Inventory mới gồm40 file bàn giao +1 inventory =41
entries. TOOLING_INVENTORY.json trong ZIP chứa SHA256 từng file; checksum toàn ZIP nằm
trong RoBep_Experiment_Tooling.zip.sha256 bên cạnh, tránh hash tự tham chiếu trong báo cáo.
Bản sao TOOLING_INVENTORY.json tại repo root khớp byte-for-byte với member trong ZIP.

1. Giữ bản tooling/evidence cũ và không sửa seal của workspace MOCK đã hoàn tất.
2. Chuyển ZIP mới và checksum sidecar sang Kaggle, kiểm `sha256sum -c
   RoBep_Experiment_Tooling.zip.sha256`, xem `unzip -l RoBep_Experiment_Tooling.zip`.
3. Giải nén vào checkout RoBep đã kiểm source; kiểm SHA256 từng file theo inventory.
   Không thay dataset/cache/source hoặc môi trường.
4. Chạy `python -B -m unittest discover -s tests -p test_gpu_uuid.py -v`.
5. Chạy lại `python -B -m experiments.kaggle_smoke --output
   /kaggle/working/robep-infra-smoke-uuid-01` từ repo root, dùng thư mục output mới.
   Kiểm cuda_logical_uuids/nvml_uuids trong smoke.json có GPU- và đúng hai UUID đã đo.
   Thiếu/mismatch/duplicate vẫn phải FAIL; không sửa evidence thành PASS.
6. Tool hash đã đổi: nếu kiểm lại E2E MOCK, dùng workspace mới. Workspace cũ có thể bị
   chặn bởi tooling drift đúng thiết kế; không bỏ guard để resume qua thay đổi tooling.

Ví dụ kiểm inventory sau giải nén, từ repo root trên Kaggle:

```python
import hashlib, json
from pathlib import Path
inventory = json.loads(Path("TOOLING_INVENTORY.json").read_text())["files"]
for name, expected in inventory.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
print("Inventory PASS")
```

Lệnh chạy lại smoke (không thực thi trong phiên sửa local):

```bash
python -B -m experiments.kaggle_smoke --output /kaggle/working/robep-infra-smoke-uuid-01
```

**Chưa xác minh GPU smoke PASS sau sửa trên Kaggle.** Một vấn đề riêng thấy khi đọc source:
smoke hiện truyền identity chỉ có phase=cpu/gpu, trong khi ResourceMonitor yêu cầu đầy đủ
branch/seed/attempt_id/configuration_hash và phase=train/final_eval. Sau UUID fix có thể
dừng tại guard identity trước workload. Báo rõ để xử lý riêng, không mở rộng bản vá UUID
hoặc bỏ guard monitor trong nhiệm vụ này.

## Giới hạn và source audit

Không sửa src/, main.py, plan.md, CLAUDE.md, results/collect.py hoặc .gitignore; không đổi
mô hình, cài package, train/eval thật, tải/dựng cache hoặc mở khóa production.
verify_source('.') PASS, source SHA aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3,
HEAD611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb. Git diff trên các file được bảo vệ rỗng;
results/runs và results/runs.jsonl chính thức vẫn không tồn tại. Không commit.
Packager kiểm CRC, exact inventory và SHA256 từng member so với file gốc; checksum
toàn ZIP được kiểm lại với sidecar sau đóng gói. Tooling vẫn bị .gitignore pattern *
ignore, nên kiểm inventory riêng thay vì dựa vào git status.

## Cập nhật CUDA UUID runtime (`torch._C._CUuuid`)

- **Nguyên nhân xác minh trên Kaggle**: `torch.cuda.get_device_properties(i).uuid` trả
  đối tượng `torch._C._CUuuid` (không phải `str`, `bytes` hay `uuid.UUID`), nên bị
  `normalize_gpu_uuid()` từ chối dù chuỗi biểu diễn là UUID vật lý hợp lệ.
- **Sửa đổi**:
  - `experiments/kaggle_smoke.py` (`_cuda_uuid_input`, `probe` dòng 20–45): tại nơi đọc
    `properties.uuid` từ PyTorch API, chuyển đối tượng tùy biến có `__str__` riêng thành
    `str` trước khi gọi `match_cuda_uuids()`; giữ nguyên `None`, thiếu thuộc tính `uuid`,
    `bytes`, `bool`, `int`, `uuid.UUID` và `object()` không ghi đè `__str__`.
  - `experiments/monitor.py`: không thay đổi và không nới lỏng `normalize_gpu_uuid()` hay
    `match_cuda_uuids()`; tiếp tục từ chối `None`, UUID thiếu/sai định dạng, MIG,
    duplicate và CUDA/NVML mismatch.
  - `tests/test_gpu_uuid.py` (`test_smoke_probe_converts_pytorch_cuuuid_objects_without_relaxing_normalizer`):
    bổ sung regression test mô phỏng đối tượng UUID kiểu PyTorch có `__str__`, kiểm tra
    `normalize_gpu_uuid()` trực tiếp vẫn từ chối đối tượng này, `probe()` chuẩn hóa được
    UUID hợp lệ, vẫn từ chối `None`/thiếu thuộc tính/sai định dạng/`MIG-`/trùng lặp và
    luôn gọi `nvmlShutdown()`.
- **Kiểm thử local (DI/MOCK, chưa chạy Kaggle/GPU thật)**:
  - Targeted UUID (`python -B -m unittest discover -s tests -p test_gpu_uuid.py -v`):
    **6 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`Ran 6 tests in 0.008s`).
  - Targeted Smoke–Monitor (`python -B -m unittest discover -s tests -p test_smoke_monitor.py -v`):
    **4 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`Ran 4 tests in 0.351s`).
  - Full regression (`PHASE6B_UUID_RUNTIME_REGRESSION.log`, `PHASE6B_UUID_RUNTIME_REGRESSION.json`):
    **246 PASS / 0 FAIL / 0 ERROR / 0 SKIP** (`Ran 246 tests in 577.728s`, `OK`,
    `exit_code: 0`, `inputs_unchanged: true`, `log_sha256`:
    `2d8adb353ba175ef3b86ff155b947d709b4870dd4d1edf86374cab2255a255f5`).
- **Đóng gói hiện tại**: `experiments/package_handoff.py` đã bao gồm đầy đủ báo cáo và test
  mới (42 file bàn giao + `TOOLING_INVENTORY.json` = 43 entries trong
  `RoBep_Experiment_Tooling.zip` và `RoBep_Experiment_Tooling.zip.sha256`). Chưa chạy lại
  smoke trên Kaggle hoặc mở khóa production.
