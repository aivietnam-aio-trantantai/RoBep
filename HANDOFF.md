# Bàn giao Experiment Runner — Phase 6A

Tooling tự động hóa lịch 15 seed × baseline/BiGRU, bảy kiểm tra trước train, đo tài nguyên,
lưu evidence và kết quả sau mỗi run. Hai sản phẩm theo BRIEF là schema `runs.jsonl`
(xem experiments/RESULT_SCHEMA.md) và vòng lặp 30 run. Không bao gồm phân tích thống kê.

**Hiện chỉ chạy dry-run/MOCK. Production code có điều kiện đã nối; mọi entry thật vẫn
khóa bằng PHASE6A_REAL_LOCKED.** Không có config/env/CLI flag mở khóa. Các lệnh có `real`
chỉ dành cho bản phát hành được review sau Phase 6B/6C, không dùng bản này để train.

## 1. Chuyển tooling

Clone fork nhánh `bigru-experiment` trên máy đích trước; kiểm source với SHA
`aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3`. ZIP không chứa source/Git/dataset/cache.

```bash
sha256sum -c RoBep_Experiment_Tooling.zip.sha256
unzip -l RoBep_Experiment_Tooling.zip
unzip RoBep_Experiment_Tooling.zip -d /path/to/RoBep
cd /path/to/RoBep
git diff --exit-code aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3 HEAD -- src/ main.py
```

Kiểm SHA256 từng file sau giải nén theo `TOOLING_INVENTORY.json`, dùng Python hashlib
hoặc công cụ checksum tương đương. Chỉ giải nén vào checkout đích đã chọn, kiểm file cũ
trước ghi đè. Allowlist chính xác nằm tại `experiments/package_handoff.py:FILES`; ZIP
có inventory checksum bên trong và checksum toàn ZIP bên cạnh. `.gitignore` pattern `*`
vẫn giữ nguyên nên không dựa vào git status để xác định tooling đã chuyển đủ.

Không chuyển approval/dataset/checkpoint/evidence thật trong ZIP tooling. Chúng do nhóm
cung cấp riêng qua kênh bàn giao đã kiểm soát. Không dùng các test doubles làm manifest.

## 2. Các lệnh dùng được ngay, không dữ liệu dự án

Từ repo root (Linux/Kaggle):

```bash
python -B -m experiments.run_experiments --config experiments/experiment_config.example.json --mode dry-run
python -B -m experiments.pipeline --config experiments/experiment_config.example.json --workspace /tmp/robep-e2e --mode mock --max-steps 2
python -B -m experiments.pipeline --workspace /tmp/robep-e2e --mode progress
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Chạy lại cùng lệnh mock/workspace để resume. Bỏ `--max-steps` để hoàn tất 30 train rồi
30 eval MOCK. Một step là một process phase, không phải thay đổi số seed. Run success
được kiểm lại evidence trước skip. Void chỉ retry bằng `--retry-void`; giữ attempts cũ.
Train complete tiếp tục ở eval; không resume giữa epoch/không finetune để thay thế retry.

```bash
python -B -m experiments.pipeline --mode restore --restore-from /tmp/robep-e2e --workspace /tmp/robep-restored
```

Restore này là MOCK. Production phải giữ nguyên approved mount paths giữa phiên và
verify toàn bộ evidence; thay path làm thay config/approval, cần review lại. Không xóa
stale lock hoặc tái tạo seal để bỏ qua lỗi. Hard interruption cần kiểm tra thủ công.

## 3. Cấu hình production và trách nhiệm cung cấp

Ba template dưới experiments/: `production_config.template.json`,
`production_manifest.template.json`, `production_handoff.template.json`.
Copy sang vị trí bàn giao riêng; path tương đối tính từ file chứa nó. Template giữ null,
không phải cấu hình thực thi đã duyệt. Timeout 14400 giây là đề xuất vận hành, cần chốt.

| Trường/nhóm | Ai cung cấp / cách lấy |
|---|---|
| source SHA, seeds 0..14, hai nhánh, r18/k7, flags/env/thread2/counts | Cố định theo plan; tooling kiểm, không sửa |
| N và chính xác subset/train/test | Trưởng nhóm quyết định; tooling đọc danh sách và kiểm N/hash |
| train_hash, cache file SHA/graph metadata/cache_hash | Tool tính từ file đã cung cấp và kiểm lại; nhóm duyệt provenance/subset, không nhập số đo bằng tay |
| patch_hash và phương pháp/provenance lịch sử | Nhóm cung cấp bằng chứng gốc; không tự sáng tạo thuật toán thay thế |
| reference split_fp | Tool tính theo prepare_run.py trong process hashseed0; nhóm duyệt baseline trước run |
| actual val FP mỗi seed | Đo bằng actual loaders sau cache filtering trên môi trường đích, lưu tự động làm manifest đã review; không suy từ reference FP |
| exact Python/torch/PyG/esm versions | Probe tự đọc, đối chiếu môi trường đã ghim và approval; không đoán hoặc yêu cầu chép tay |
| GPU UUID/name/logical mapping | Probe CUDA/NVML tự đo, nhóm chọn GPU; launcher dùng full UUID, device_id=0 trong child |
| RAM/VRAM/duration/PID/checkpoint digest/predictions | Worker/monitor/finalizer tự ghi, người dùng không nhập |
| test_labels, evaluation_inputs | Thu từ dữ liệu chính thức bằng quy trình read-only được duyệt; exact IDs/labels/file hashes, không lấy từ predictions |
| paths.repository/data/cache | Checkout đã kiểm; data phải resolve về repository/data, cache về data/region_cache; mount dữ liệu chỉ đọc |
| paths.artifacts/results/state | Workspace ngoài repo; artifacts=workspace, results=workspace/results, state=workspace/state |
| runtime/evaluation/resource/output policies | Nhóm review tác động hooks, deferred toàn bộ30 checkpoint, sampled process-tree RSS/NVML và duration sum hai phase |
| approvals và checksum bundle độc lập | Nhóm review tài liệu/evidence rồi cung cấp qua kênh riêng; hash integrity không phải chữ ký số |

Không yêu cầu nhập peak RAM, GPU PID, params hoặc fingerprint bằng tay. Expected values
được import từ evidence đã đo và duyệt; observed values luôn được đo lại khi worker chạy.

## 4. Hợp đồng manifest và approval

Manifest gồm train_hash, exact `test` pairs, `test_labels` theo protein ID, cache contract
trong experiments/README.md, `evaluation_inputs` mapping path tương đối từ data tới full
SHA256, `patch_provenance` gồm patch_hash/method/evidence_sha256. Inventory input phải
bao phủ cả validation và final eval: PDB, epitopes/species, embeddings, coords/RSA,
sphere radius18; region cache train/test thôi chưa đủ. Không dựng lại hoặc tải file thiếu.

Handoff trỏ config/manifest kèm SHA256 file. Mỗi approval trong production.APPROVALS
phải có scope=production, status=approved, approval_id, reviewer, ISO timestamp,
evidence_sha256, configuration_hash, manifest_hash và source_sha. Hai object hashes
dùng SHA256 của `_encode()` (sorted keys, indent2, newline cuối), còn file hash dùng bytes.
runtime_acceptance còn khóa `runner_hash=experiments.pipeline.tool_hash()`;
runtime_hooks có đủ production.POLICIES với giá trị approved-production;
evaluation_policy ghi `policy=all-30-checkpoints-before-test`.

Nhóm giữ approval/evidence gốc; operator nhận checksum bundle qua kênh độc lập. Loader
kiểm tính toàn vẹn và liên kết, không thể chứng minh danh tính reviewer chỉ từ JSON.
Không có hệ thống ký số/approval service mới. Sửa tooling/config/manifest cần review lại.

```bash
python -B -m experiments.pipeline --mode handoff-check --workspace /kaggle/working/robep-runs --bundle /path/to/handoff.json --bundle-sha256 <SHA256_NHOM_CUNG_CAP>
```

Read-only; đủ schema vẫn `executable=false`, không có runtime evidence thì không hợp lệ.

## 5. Bảy phép kiểm và evidence

1. Train/val/test dataset có graph/antigen; train có batch thực không rỗng.
2. Exact train hash và N khớp manifest; không overlap train/test.
3. Cache stamp, manifest, nội dung và membership đúng dữ liệu.
4. Chỉ load cache; chặn build/save trước body, ghi events.
5. Set2 sau import Trainer rồi kiểm threads2 trước train.
6. Model chính của Trainer đúng số params và cờ/config branch.
7. Exact Python/libs, reference FP và actual validation FP của từng seed/cặp.

FAIL hoặc UNVERIFIED đều chặn train. Completion train_complete chưa phải success.
Finalizer còn yêu cầu locked best AUPRC checkpoint, exact state keys/shapes, prediction
coverage/labels/full precision pooled AP, hai phase measured resources đúng PID/attempt,
không lấy validation hay best MCC thay metric chính.

Mỗi attempt: request.json, completion.json, worker.log, train_resources.json,
models/RoBep/<attempt>/best_auprc_model.bin và checkpoint_lock.json; eval_<uuid>/ chứa
request/log/evaluation/resources. Canonical JSON ở results/runs, JSONL cập nhật mỗi
success. State/history và seal ở workspace. Không sửa artifacts khi resume.

## 6. Runtime và điều kiện mở khóa

Thực hiện KAGGLE_SMOKE.md trước, không dùng data dự án cho basic smoke. Sau đó nhóm
cho phép runtime acceptance riêng: mount official cache/input read-only; verify actual
loader splits hai process, RNG probe, parameter counts, checkpoint đọc strict và source
eval fallbacks. Source vẫn có khả năng tạo sphere/embedding hoặc tải PDB nếu thiếu;
input completeness, offline/read-only mounts và fallback semantics phải được kiểm
trước release. Không dùng test set để debug hoặc chọn policy.

Chưa xác minh local: PyTorch/PyG/HDF5 thật, CUDA/NVML, actual filtered FP, Kaggle
persistence/cleanup. Các điểm này không trở thành PASS vì DI tests pass.

Lệnh dành cho bản phát hành tương lai sau đủ scientific/runtime approvals và review
thay đổi khóa; **bản Phase 6A hiện tại sẽ từ chối**:

```bash
python -B -m experiments.pipeline --mode real --workspace /kaggle/working/robep-runs --bundle /path/to/handoff.json --bundle-sha256 <SHA256_NHOM_CUNG_CAP>
```

Cùng bundle/workspace để resume; explicit --retry-void khi được phép retry lỗi. Không
gọi main.py trực tiếp để né guards. Không chạy install.sh, pip requirements, prepare_run.py
hoặc apply_patches.py như bước tự động của tooling: chúng có thể sửa data/cache/source.
Không mở khóa trong Phase 6A; bàn giao code và checklist cho Phase 6B/6C.
