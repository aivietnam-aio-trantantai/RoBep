# Phase 6B — hướng dẫn chuẩn bị, chưa thực thi trong Phase 6A

## Basic infrastructure, không dataset/model dự án

1. Ghim môi trường notebook, kiểm Python 3.13.x và exact versions với nhóm. Nếu thiếu
   package, dừng và dùng quy trình môi trường được duyệt; không tự cài/nâng/hạ local.
2. Giải nén/verify tooling theo HANDOFF.md. Có sẵn torch, torch-geometric, torch-scatter,
   esm, h5py, psutil, nvidia-ml-py. Probe không import bce hoặc Trainer.
3. Sau khi nhóm cho phép workload hạ tầng nhỏ trên Kaggle:

```bash
python -B -m experiments.kaggle_smoke --output /kaggle/working/robep-infra-smoke-01
```

Script opt-in Linux đọc versions, CUDA availability, thử PyG/scatter operators CPU/GPU,
đối chiếu UUID CUDA logical với NVML, kiểm disk/filesystem atomic write/read. Sau đó
spawn CPU allocation8MiB và GPU tensor4MiB trong child riêng, giữ khoảng3giây để monitor
sample theo PID. Kiểm resources complete, RSS>0, VRAM>0 ở GPU child và cleanup monitor.
NVML shutdown trong finally. Không dùng system GPU memory làm VRAM run; allocator/context
overhead có thể khiến VRAM lớn hơn tensor. Nếu UUID API không có, probe FAIL, không đoán index.

Output gồm smoke.json, per-phase logs/resources; artifact kind INFRASTRUCTURE_SMOKE,
không phải run khoa học và không được copy vào runs.jsonl. `runtime_acceptance=false`
ngay cả basic smoke PASS. Nếu probe fail, giữ output và điều tra, không sửa thành PASS.
Timeout60giây; dùng workspace mới cho lần thử khác.

4. Chạy dry-run, full E2E MOCK và regression trên Linux theo HANDOFF.md; kiểm đủ30
   success MOCK, resume không chạy lại success. Kiểm filesystem/disk còn đủ cho cache,
   checkpoints/logs/predictions/evidence/history theo ngân sách nhóm chốt; script chỉ đo
   free disk, không tự đặt ngưỡng hoặc xóa file.
5. Lưu output sang nơi bền vững đã chọn, mở phiên Kaggle khác và kiểm hashes/restore
   MOCK. Kiểm cleanup sau timeout/interruption trên môi trường đích. Basic smoke không
   chứng minh hard-kill recovery hay NVML ổn định suốt một train run dài.

## Acceptance riêng cần official cache và bindings thật

Chỉ làm sau explicit approval của nhóm trong Phase 6B/6C, không chạy ở Phase 6A:

- Verify data/cache manifests, hashes/stamp/membership chỉ đọc; không tự gọi prepare_run.
- Dùng loader thật seed0 trong hai fresh processes, hashseed0/exact Python, lưu actual
  val IDs/FP; tạo baseline FP per-seed từ cache filtering, review trước train.
- Kiểm hai model branch/counts, threads2 sau import; RNG trước/sau batch probe.
- Kiểm Trainer output routing sang attempt, nguồn data BASE_DIR vẫn repo/data; mount
  data read-only và tắt network. Kiểm đầy đủ validation inputs mà không dùng test set debug.
- Source AntigenChain có nhánh tạo sphere/embeddings/tải PDB; đối chiếu inventory và
  quyền mount; runtime fallback/skip region cần kiểm bằng dữ liệu kiểm thử được duyệt.
  Kiểm cả key HDF5: antigen.py dùng `f"r{radius}"`, nên eval radius=18.0 tìm `r18.0`.
  Chỉ có file sphere hoặc key `r18` chưa chứng minh tương thích; thiếu key có thể kích
  hoạt recompute. Chưa có cache thật để xác minh điểm này, không tự sửa cache/key.
- Kiểm strict checkpoint reader, best AUPRC selection, evaluator signature/arrays/labels,
  không dùng test AUPRC/threshold để chọn cấu hình. Không chạy final test trước khóa đủ30.
- Kiểm đo RAM/VRAM thật theo PID/UUID, duration/interval/overhead, retry/restore giữa phiên.
- Nhóm review evidence, policies và checksum tooling/config/manifests; phát hành riêng
  việc mở khóa sau Phase 6B/6C. Không đổi boolean để coi toàn bộ acceptance đã hoàn thành.
