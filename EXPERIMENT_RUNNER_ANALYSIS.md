# Phân tích repository RoBep để xây dựng Experiment Runner

Ngày phân tích: 2026-11-25 (Asia/Bangkok). Ngôn ngữ: tiếng Việt. Phạm vi: phân tích tĩnh, không triển khai runner.

Quy ước bằng chứng:
- **ĐÃ XÁC MINH**: đọc trực tiếp source/tài liệu hoặc chạy lệnh Git chỉ đọc. Không đồng nghĩa đã kiểm thử runtime.
- **SUY LUẬN / ĐỀ XUẤT**: thiết kế rút ra từ source, cần kiểm thử trước thí nghiệm.
- **CHƯA XÁC MINH**: không có artifact, môi trường hoặc phép đo cần thiết trong phiên này.

Các dẫn chứng `file:dòng` dùng số dòng của checkout được nêu ở mục 2. Số liệu hạ tầng trích tài liệu không phải kết quả đo mới. Không có kết quả thí nghiệm nào được tạo trong phiên phân tích.

## 1. Executive Summary

Mục tiêu là tự động hóa 15 seed × hai nhánh `base`, `bigru`, chạy tuần tự; giữ nguyên source đã ghim, cấu hình khoa học và dữ liệu; lưu artifact có thể kiểm toán và resume giữa các phiên.

**ĐÃ XÁC MINH — những phần đã có:** `prepare_run.py` chuẩn bị dữ liệu và manifest môi trường; hai bản vá đã nằm trong source; `check_dims.py`, `test_hashseed.py`, `test_region_gru.py` cung cấp kiểm tra riêng; `results/collect.py` tổng hợp JSON; train tự lưu checkpoint/history; eval trả cả nhãn và xác suất theo từng protein (`prepare_run.py:73-256`; `results/collect.py:18-125`; `trainer.py:139-152,277-304,921-935`; `results.py:120-139,188-207`). Trong các dẫn chứng rút gọn ở đây và bên dưới, `trainer.py`, `results.py`, `loading.py`, `metrics.py` thuộc `src/bce/utils/`; `data.py` thuộc `src/bce/data/`; `antigen.py` thuộc `src/bce/antigen/`; `RoBep.py` thuộc `src/bce/model/`.

**Các phát hiện ảnh hưởng trực tiếp đến runner:**

1. `measure_ram.py` không có trong checkout, kể cả tìm file bị ignore. Chưa có bằng chứng về monitor tài nguyên có thể tái sử dụng.
2. `trainer.py:22` thực thi `torch.set_num_threads(12)` khi import. Lệnh CLI thuần không đáp ứng quy định 2 thread; cần worker bên ngoài đặt lại **sau import** và kiểm tra trong cùng tiến trình.
3. `Trainer.train()` tự chấm test hai lần, bằng best AUPRC rồi best MCC (`trainer.py:331-356`). Không có cờ tắt hai lần này. Nếu test phải chờ giai đoạn báo cáo cuối, cần chốt cơ chế chặn ở worker, không được giả định `--eval` tắt nó.
4. `split_fp=718d6edf9aee` là giá trị kỳ vọng của phép chia **danh sách train cấu hình, seed 0** trong `prepare_run.py:208-230`; không phải fingerprint của dữ liệu giả trong `test_hashseed.py`, cũng chưa chứng minh bằng fingerprint của loader thật sau lọc cache.
5. `collect.py` yêu cầu `split_fp` giống nhau toàn bộ run, nhưng validation thật thay đổi theo seed. Cần hai trường có nghĩa khác nhau: fingerprint tham chiếu seed 0 và fingerprint validation thực tế từng run.
6. `collect.py` không kiểm đủ seed 0–14, không kiểm AUPRC hữu hạn/[0,1], và vẫn ghi JSONL khi đã phát hiện lỗi (`results/collect.py:57-121`). Không dùng exit code của nó làm điều kiện duy nhất để công nhận hoàn tất.
7. Chưa tìm được thuật toán tạo **patch_hash tổng hợp** `1e855bac91ea`. `apply_patches.py:46-48,75-79` chỉ hash riêng từng file; `prepare_run.py:237-244` không xuất patch_hash.
8. Dữ liệu bootstrap **đã có** trong `evaluate_model()['protein_results']` và CSV. 14 trường run JSON tự chúng chưa đủ; runner cần liên kết artifact theo protein và checkpoint (`results.py:137-138,292-323`).
9. `--radius` là float 18.0, còn key HDF5 được ghép thẳng `r{radius}`. Cần kiểm tra input có key `r18.0`, `r18` hay cả hai; thiếu key eval sẽ tự tính coverage và mở HDF5 để ghi (`main.py:38`; `antigen.py:716-722,774-784`).

**Kết luận thiết kế:** parent runner nhẹ + worker riêng từng run + chế độ đánh giá cuối; tận dụng `Trainer`, `evaluate_model`, artifacts có sẵn. Các hook trong worker chỉ là đề xuất, phải được chốt trước run đầu, ghi phiên bản và kiểm thử. Chưa có lý do triển khai lại kiến trúc, loss hay epoch loop.

## 2. Repository và phiên bản source code

### 2.1 Kết quả kiểm tra Git

**ĐÃ XÁC MINH tại đầu phiên:**

| Thuộc tính | Giá trị |
|---|---|
| Workspace | `C:/Users/LEGION/Desktop/AIO/RS_CO_TRANG/Tai/RoBep` |
| Branch | `bigru-experiment` |
| HEAD | `611b6b9ca9b71f82c5856cdfb8b1a35ff8fa31cb` |
| Commit message | `gop prepare_run.py` |
| SHA source ghim | `aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3` |
| `git status --porcelain=v1 --untracked-files=all` | Rỗng trước khi tạo báo cáo |
| Ghim → HEAD, `src/ main.py` | Không khác, exit 0 |
| HEAD → working tree/index, `src/ main.py` | Không khác, exit 0 |
| Untracked trong `src/ main.py` | Không có |

Các lệnh kiểm tra độc lập cần giữ trong runner:

```bash
git branch --show-current
git rev-parse HEAD
git status --porcelain=v1 --untracked-files=all
git cat-file -e aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3^{commit}
git diff --exit-code aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3 HEAD -- src/ main.py
git diff --exit-code HEAD -- src/ main.py
git ls-files --others --exclude-standard -- src/ main.py
```

`git diff HEAD` bao gồm trạng thái file tracked hiện tại so với HEAD, bắt được cả thay đổi staged lẫn unstaged; lệnh untracked bổ sung phần Git diff không xét. Cần chính sách rõ cho `.pyc`/egg-info được upstream track: kiểm toán mọi khác biệt, không âm thầm bỏ qua source Python. Worker có thể dùng `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=<repo>/src` để hạn chế phát sinh file.

`prepare_run.py` chỉ kiểm bốn file ở `CODE` (`:33-34`), dùng ghim→HEAD (`:104-108`) và `git diff` không có HEAD (`:120-122`). Vì vậy nó **không thay thế** kiểm tra toàn `src/`, và kiểm dirty riêng đó bỏ sót staged-only changes. Đây là khác biệt giữa comment và lệnh thực thi.

### 2.2 Tài liệu đã đọc và cách áp dụng

Đã đọc toàn bộ `CLAUDE.md`, `plan.md`, `BRIEF_Nhat_update.md`, `results/README.md`, cùng README chung trong các lượt trước. Không có `BRIEF_B.md` trong checkout; `results/README.md` vẫn nhắc tên này. Không tìm thấy `AGENTS.md` trong workspace.

Kế hoạch chốt 15 cặp, AUPRC residue-level là metric chính; khoảng tin cậy t 95% cho hiệu theo cặp, bootstrap cả seed/protein 2.000 lượt là báo cáo bổ sung. Kill criterion: CI hoàn toàn âm, hoặc inconclusive và hiệu trung bình < 0.002 (`plan.md`, mục 4–6). Không sửa phần frozen; đính chính mục 12 ghi chỉ hai bản vá thực sự.

Mục 10 dù có dấu tick vẫn ghi việc so sánh validation thật trong hai tiến trình còn phải làm. Không coi dấu tick là bằng chứng hoàn tất đầu-cuối. Brief mới yêu cầu N antigen configurable; giá trị N và hash mới phải chốt trước run đầu. Chưa có kết quả so sánh được xác nhận trong phiên này.

## 3. Các chức năng đã triển khai

### 3.1 `prepare_run.py` — tái sử dụng có điều kiện

**CLI hiện có**, chỉ minh họa, không chạy trong phiên này:

```bash
python prepare_run.py --src <data-goc> --work <data-lam-viec> \
  --repo <repo> --n-train <N> \
  --commit aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3 \
  --env-out <manifest-env.json>
```

`--src`, `--work`, `--n-train` bắt buộc; repo mặc định là thư mục script, commit mặc định là SHA ghim, env mặc định `<work>/env.json` (`:74-81,248-250`).

**Luồng thực tế:**

| Bước | Hành vi và I/O | Dẫn chứng |
|---|---|---|
| Kiểm đường dẫn | Cấm src=work và work nằm dưới src | `:89-92` |
| Kiểm code | Kiểm commit có tồn tại, bốn file khớp ghim; kiểm chuỗi bản vá/GRU/flag; kiểm unstaged của bốn file | `:99-122` |
| Kiểm môi trường | Import torch/PyG/bce, yêu cầu CUDA; chưa kiểm scatter forward | `:127-130` |
| Copy dữ liệu | Duyệt top-level src, bỏ `.zip`, `.goc`; luôn copy lại `epitopes`; các mục khác có cùng số file thì bỏ qua | `:132-144` |
| Tập con | Yêu cầu nguồn có 574 train; chọn N bằng sort + shuffle seed 12345; chỉ sửa train của bản work | `:148-170` |
| Kiểm file | Kiểm train có sphere/rsa/pdb; chưa kiểm embeddings, coords hoặc tất cả test assets | `:178-192` |
| Cache stamp | Nếu stamp vắng/khác hash: xóa region_cache, tạo lại và viết stamp mới | `:194-203` |
| Cache integrity | Gọi `check_cache(work)` | `:205-206` |
| Fingerprint | Subprocess hash seed 0; chia danh sách train bằng seed 0; kiểm Python allowlist và hash chuẩn khi N=250 | `:208-233` |
| Manifest | Ghi commit, code_commit, python, split_fp, train_hash, N, torch/CUDA/GPU/PyG/esm/CPU count | `:235-251` |

**Hàm có thể tái sử dụng:** `nfiles(p)` (`:44-45`) chỉ đếm file; `check_cache(data_dir)` (`:48-70`) kiểm HDF5 có `num_samples>0` và `graph_{n-1}/covered_indices`. `main()` được guard ở `:255-256`, nên import module không chạy setup.

**Giới hạn phải xử lý ở runner:**
- Đây là script **có ghi/xóa**, không phải preflight read-only. Không gọi lại trước từng run. Copy `epitopes` luôn thực hiện; không trỏ work trực tiếp vào input hoặc thư mục shared chưa kiểm soát.
- `check_cache()` xóa file lỗi, bỏ qua nếu thiếu h5py và coi không có cache là bình thường. Không bảo đảm cache tồn tại, mọi graph đủ trường, tensor đúng shape, antigen membership đúng hoặc file chưa hỏng ở giữa (`:51-70`). Không dùng hàm này trực tiếp trên Input cache symlink read-only.
- Same file count không chứng minh cùng nội dung (`:138-139`). Stamp mới viết chỉ chứng minh script đã ghi chuỗi hash, không chứng minh cache ngoại nhập được tạo bằng danh sách đó.
- `--work` **không đổi** `BASE_DIR` của bce. Nếu work không nằm ở `<repo>/data`, train vẫn đọc nơi khác (`constants.py:3`; `loading.py:114`; `data.py:475`). Runner phải bố trí đường dẫn đúng.
- Python được chấp nhận chính xác `3.13.14`, `3.13.16` (`:28,220`), không phải mọi 3.13.x. N≠250 chỉ in hash mới; không so với một manifest chuẩn mới (`:226-233`).
- Thiếu kiểm train/test disjoint, full HDF5 validation, thread, model params, peak memory, run/resume, patch_hash và actual validation fingerprint.

**ĐỀ XUẤT:** chạy một lần ở giai đoạn setup có chủ đích, trước khi gắn cache chính thức; sau đó xác minh cache Input và bố trí read-only. Nếu chọn phương án symlink tiết kiệm disk từ đầu thì không gọi nguyên `main()` trên cấu trúc đó: cần adapter setup mới sử dụng đúng thuật toán subset/hash nhưng không copy cây dữ liệu lớn. Chốt lựa chọn này trước triển khai.

### 3.2 `measure_ram.py`

**CHƯA XÁC MINH / FILE THIẾU:** không có file trong tìm kiếm filesystem gồm hidden/ignored và `git ls-files '*measure*'`. Không thể mô tả CLI, hàm, output hoặc khẳng định có monitor sẵn. Cần trưởng nhóm cung cấp nếu file nằm ở notebook/server khác. Nếu không có, viết monitor parent mới; không dựng lại một script chưa được xem chỉ dựa vào tên.

### 3.3 Các script khác

| File | Chức năng thực tế, I/O, CLI/cách dùng | Tái sử dụng và phần thiếu |
|---|---|---|
| `check_dims.py:1-15` | `python check_dims.py`; không argparse. Tạo hai model mặc định, in tổng params/kích thước, assert final_node_dim 769/897 và classifier input 1538/1794 | Đếm params bằng `sum(p.numel()...)` hữu ích; **không assert tổng params đúng hằng số**, không dùng args của run thật. Có top-level execution, không import vào worker để kiểm vì tiêu thụ RNG |
| `apply_patches.py:23-82` | `python apply_patches.py`; không argparse. Tìm/thay hai chuỗi, bảo toàn newline, abort nếu không nhận diện; đọc lại và in hash từng file | `patch`, `sha` có thể tham khảo; module chạy vòng patch ở top-level nên **không import** để chỉ lấy hàm. Source hiện đã vá: runner chính thức chỉ kiểm, không tự vá |
| `test_hashseed.py:22-124` | `python test_hashseed.py`; chế độ con `child`. Sinh 250 key giả, seed 0, chạy 5 subprocess không hashseed và 5 có hashseed, kiểm tính ổn định | `split_once`, `digest` mô tả thuật toán, nhưng top-level chạy test; không phải actual dataset fingerprint. Không assert hash phải bằng `718d6edf9aee` |
| `test_region_gru.py:13-128` | `python test_region_gru.py`; không CLI. CPU tensor giả, 8 assertions: shape, batch/single, gap, thứ tự, indices lỗi, singleton/padding | Smoke test kiến trúc; không xác nhận toàn pipeline/cache/checkpoint. Có top-level seed/model; nên subprocess |
| `results/collect.py:15-125` | `python results/collect.py`; không CLI; đọc `results/runs/*.json`, viết `results/runs.jsonl`, exit 0/1 | Tái sử dụng qua subprocess, không gọi `main()` nhiều lần trong một process vì lists `problems/runs/voided` là global và không reset (`:31-33`). Cần validator bổ sung |
| `requirements.txt:2-31` | Pin dependency cũ, gồm torch 2.5.0, PyG 2.6.1, esm 3.1.3 và notebook packages | Không dùng nguyên file trên môi trường người dùng; không có logic runner |
| `setup.py:1-8` | Setuptools package `bce`, version 0.1, package_dir `src`; ví dụ `python -m pip install --no-deps -e .` | Không khai báo install_requires; cài package không bảo đảm đủ dependency. Có thể dùng PYTHONPATH để tránh egg-info tracked bị đổi |
| `main.py:15-201` | Parse args → seed → eval/finetune/train. Train gọi `Trainer(args).train()`; eval in metric và lưu qua evaluator | Tái sử dụng parser và Trainer qua worker. Không có run sweep, resume, monitor hoặc strict preflight |

### 3.4 CLI `main.py` cần biết

**ĐÃ XÁC MINH:** `--mode` mặc định train, `--seed=42`, `--device_id=0`; `--timestamp` đặt tên output; `--val` mặc định false; `--use_region_gru` mặc định false; `--gru_hidden=64`, `--gap_dim=16`; `--radii` list int và `--radius` float là **hai tham số khác nhau** (`main.py:20-90`).

Train chuẩn để biểu diễn cấu hình (chưa đủ các guard của runner):

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python -u main.py --mode train --val --k_list 7 --radii 18 \
  --seed <0..14> --device_id 0 --timestamp <attempt-id> [--use_region_gru]
```

Eval chuẩn chỉ được dùng ở phase cuối:

```bash
python -u main.py --mode eval --model_path <exact-best_auprc_model.bin> \
  --radius 18.0 --k 7 --split test --device_id 0
```

Giữ defaults: batch_size 64, num_epoch 120, lr 5e-5, weight_decay 1e-5, patience 15; mixed_precision false; zero_ratio 0.3, undersample 0.5, encoder esmc, scheduler cosine_restart, gradnorm true (`main.py:31-118`). `--eval` được parse nhưng không đọc trong dispatch; `--eval_antigens`, `--val_antigens_file`, `--optimization_metric` không được truyền ở nhánh eval; `k_optimization` có trong choices nhưng rơi vào `ValueError` của main (`main.py:25,36-47,129-198`). Không dựa vào các cờ này để tạo chức năng chưa có.

## 4. Luồng train/eval

### 4.1 Train, seed, validation và checkpoint

1. Import `Trainer` ngay ở `main.py:11`, kéo theo import data/model/evaluator và đặt threads=12 (`trainer.py:14-22`).
2. `main()` parse args rồi `set_seed(args.seed)` (`main.py:125-127`). Hàm này chỉ seed torch CPU/CUDA, không seed numpy hoặc Python random (`tools.py:3-8`). Không có bảo đảm deterministic CUDA đầy đủ ở đây.
3. `Trainer.__init__()` gọi `create_data_loader(...seed=args.seed,val=args.val,verbose=False)` (`trainer.py:112-121`). Với val true nhận ba loader; thiếu val sẽ dùng test_loader làm val_loader (`:123-129`).
4. Data loader lọc cache, chia train/val ở mức protein; gọi lại torch.manual_seed và random.seed trước shuffle (`data.py:1227-1264`). Sampling graph cũng dùng random.seed (`data.py:53-55,798-803,1295-1314`).
5. Tạo directories theo `--timestamp`, nếu không truyền dùng giờ máy đến giây. Không có nhãn seed/branch tự động, không chống overwrite khi timestamp trùng (`trainer.py:139-152`). Dùng attempt-id riêng cho mỗi lần chạy.
6. Tạo model bằng `get_model(args)`, AdamW, scheduler, CLoss và GradNorm task-weight optimizer (`trainer.py:155-205`). `--use_region_gru` đi qua args→constructor (`main.py:75-78`; `RoBep.py:533-541`), tạo RegionBiGRU và nối feature trước pooling/classifier (`RoBep.py:184-189,298-301`). Typo CLI không được argparse nhận sẽ lỗi parse; lỗi silent defaults xảy ra khi Namespace/dict thiếu hoặc sai key hợp lệ của constructor. Không khẳng định mọi typo CLI đều âm thầm chạy baseline.
7. Train chuyển model/loss sang GPU, in bảng params, lặp epoch train rồi validate (`trainer.py:242-269`). Validation gom node trên mọi region; residue xuất hiện nhiều region được đếm nhiều lần (`trainer.py:727-736,755-770`).
8. Lưu `best_auprc_model.bin` khi node_auprc tăng nghiêm ngặt từ best=0; lưu best MCC riêng. Patience reset khi **một trong hai metric** cải thiện, không chỉ AUPRC (`trainer.py:254-301`). Nếu AUPRC không vượt 0 thì file best AUPRC có thể không xuất hiện: runner phải kiểm.
9. `last_model.bin` được lưu sau kiểm early-stop; epoch gây break không ghi last (`trainer.py:299-304`). Checkpoint chỉ gồm state/config/class/version/threshold, không optimizer/scheduler/RNG/epoch (`RoBep.py:401-407`). Do đó không hỗ trợ resume chính xác giữa epoch; không dùng finetune như resume tương đương.
10. Lưu history JSON và plot (`trainer.py:311-312,921-935`), rồi tìm k, rồi hai test evaluations.

Không có file stdout log tự động trong đường main/train đã truy vết; runner phải redirect stdout+stderr. History ở `results/RoBep/<attempt-id>/training_history.json`; config và ba checkpoint ở `models/RoBep/<attempt-id>/` (`trainer.py:144-152,928-930,1102-1104`). Config bỏ qua một số thông tin như val, k_list, hash/environment; phải lưu toàn args riêng (`trainer.py:1063-1104`).

### 4.2 Những lần gọi evaluator

| Giai đoạn | Checkpoint và tập dữ liệu | Lưu output | Dẫn chứng |
|---|---|---|---|
| Validation từng epoch | Model đang train, val_loader; không gọi evaluate_model | History node/graph metrics | `trainer.py:267-281,701-770` |
| Tìm k sau train | **Best MCC**, danh sách protein lấy từ val_loader; `split='val'` bị antigens override | Không lưu eval files; có k optimization JSON nếu thành công | `trainer.py:795-825,872-875` |
| Test thứ nhất | **Best AUPRC**, test; threshold truyền `self.best_threshold` vốn cập nhật từ best MCC | `auprc_results.json`, `auprc_protein_results.csv` | `trainer.py:288-289,334-343`; `results.py:197-205,317-323` |
| Test thứ hai | Best MCC, test | `mcc_results.json`, `mcc_protein_results.csv` | `trainer.py:347-356`; cùng logic lưu |
| `--mode eval` | Chính xác `--model_path`, split chỉ định, không lấy kiến trúc từ CLI GRU | Prefix từ tên checkpoint | `main.py:129-146`; `antigen.py:891-894`; `RoBep.py:445-469` |

Sau bản vá, k_values là `list(self.args.k_list)` (`trainer.py:803`), nên `[7]` chỉ thử 7. Nếu eval k lỗi hoặc MCC≤0, fallback về args.k, mặc định 7 (`:836-881`; `main.py:41`). JSON `k_tested` vẫn hard-code 1..14 (`trainer.py:899`): kiểm k_results/args, không dùng trường này làm bằng chứng đã thử 14 k.

**Hệ quả quan trọng:** `Trainer.train()` không trả kết quả (hàm kết thúc sau eval thứ hai, `trainer.py:345-358`); lấy stdout AUPRC cuối dễ lấy nhầm best MCC. Phải lấy JSON có prefix `auprc` hoặc intercept kết quả đúng checkpoint. AUPRC in stdout chỉ có 4 chữ số (`main.py:141`, `results.py:230`), không dùng để tính chênh lệch chính thức.

### 4.3 Metric cuối và dữ liệu bootstrap

`evaluate_model` (`results.py:11-13`) có signature:

```python
evaluate_model(model_path, device_id=0, radius=18.0, threshold=0.5, k=5,
               verbose=True, split="test", save_results=True, output_dir=None,
               encoder="esmc", antigens=None)
```

Cần truyền rõ k=7, checkpoint và threshold policy. Nếu muốn ngưỡng từ chính checkpoint thì truyền `threshold=None` (default của hàm là 0.5; CLI lại truyền args.best_threshold default None). Ngưỡng không thay đổi xác suất/AUPRC nhưng thay đổi voting (`antigen.py:891-894,1105-1110`). Chọn chính sách secondary metrics trước khi chạy; không silently sửa so với train vốn truyền threshold best MCC.

Luồng: lấy antigens từ đối số explicit hoặc load_data_split → tạo AntigenChain → evaluate từng protein → ghép labels/probabilities theo residue_index → tính pooled metric (`results.py:39-95,147-159`). Antigen evaluate xếp hạng region bằng sigmoid global_pred, lấy top k rồi lấy trung bình xác suất node trên region có residue đó (`antigen.py:995-1017,1055-1056,1087-1106,1140-1149`). Residue ngoài top-k được gán **0.01**, dù comment nói 1e-5 (`:1148-1149`).

**Metric chính dùng `sklearn.metrics.average_precision_score`**, không phải diện tích hình thang PR curve (`metrics.py:95`). `protein_results[*]['pr_auc']` lại dùng `auc(recall, precision)` (`results.py:113-118`): không lấy trung bình trường này để thay metric chính hoặc bootstrap pooled AP.

Return dict (`results.py:188-195`):

```text
probability_metrics: auprc, auroc, auroc0-1, binary metrics, curves, thresholds...
voted_metrics: metrics từ nhãn voting
predicted_metrics: metrics từ nhãn dự đoán theo threshold truyền vào
overall_stats: num_proteins, total_residues, total_true_epitopes, ratios...
protein_results: list[dict] theo protein
threshold: đối số threshold đầu vào, có thể None
```

Mỗi protein có pdb_id, chain_id, num_residues, `true_epitopes` là **mảng 0/1**, `predicted_probabilities` là mảng float cùng thứ tự, và các scalar stats (`results.py:121-139`). Return này đủ để bootstrap seed/protein. File JSON summary bỏ protein_results, nhưng CSV lưu đầy đủ hai mảng dưới dạng text list (`results.py:292-323`). Đọc CSV bằng dtype string cho ID, decode mảng bằng JSON parser nếu hợp lệ hoặc `ast.literal_eval`, tuyệt đối không `eval`; kiểm length, nhãn nhị phân, xác suất hữu hạn/[0,1].

CSV không lưu residue numbers. Nếu cần mapping residue cụ thể, worker quan sát `antigen_chain.residue_index` tại evaluator và lưu sidecar; bootstrap chỉ cần position-aligned arrays với cùng protein ID. Bắt buộc đối chiếu protein set, labels và lengths giữa seed/nhánh trước bootstrap. Mỗi lượt bootstrap lấy mẫu lại seed pair và protein bằng cùng draws cho hai nhánh; nối arrays của protein được lấy mẫu (giữ multiplicity), tính lại pooled AP mỗi seed rồi hiệu và trung bình. Chốt cách bootstrap chi tiết với người C vì plan chưa mô tả percentile/BCa và cách tổ chức draws.

**Lỗi có thể bị che:** evaluator catch exception rồi bỏ protein (`results.py:141-144`); arrays tổng được append trước khi protein_results append (`:93-139`), nên có thể arrays summary gồm protein không có hàng CSV nếu lỗi xảy ra giữa hai bước. Guard phải kiểm đủ 144 IDs theo split, sum(num_residues)=overall total, recompute AP từ CSV khớp summary. `metrics.py:72-73` thay NaN/Inf và `:116-121` trả metric 0 nếu lỗi; phải validate raw arrays trước khi công nhận run. Antigen evaluator còn có catch bỏ region (`antigen.py:954-969,1020-1047,1112-1138`): đủ protein chưa chứng minh không mất region, cần hook quan sát/strict-error policy nếu yêu cầu chứng minh đầy đủ.

Thêm lỗi API: `evaluate_model(save_results=True, output_dir=explicit)` dùng `model_name` chưa được gán, vì biến chỉ tạo trong nhánh `output_dir is None` (`results.py:197-205`). Tránh bằng `save_results=False` rồi gọi `save_evaluation_results(..., prefix='auprc')`, hoặc dùng path mặc định. Chưa sửa source.

## 5. Dữ liệu, cache và fingerprint

### 5.1 Cấu trúc dữ liệu

`BASE_DIR=Path(__file__).resolve().parents[3]` (`constants.py:3`), do đó đường dẫn neo ở repository chứa source được import, không phải cwd hay `--work`. Cần kiểm `bce.__file__` để tránh import nhầm package đã cài ở nơi khác.

```text
<repo>/data/
  epitopes/data_splits.json       # {"train": [[pdb, chain], ...], "test": [...]}
  epitopes/epitopes.csv           # antigen_name, binary_label được đọc
  pdb/<pdb>.pdb                  # hoặc antigen_structs/<pdb>_<chain>.pdb
  coords/<pdb>_<chain>.npy
  rsa/<pdb>_<chain>.npy
  embeddings/esmc/<pdb>_<chain>.h5 # dataset embedding
  antigen_sphere/<pdb>_<chain>.h5 # group r18 hoặc r18.0 cần kiểm đúng caller
  region_cache/.train_hash
  region_cache/sphere_r18/train_dataset_complete.h5
  region_cache/sphere_r18/test_dataset_complete.h5
  species.json                   # get_species có nhánh fallback
```

Dẫn chứng: `loading.py:20-55,114-142`; `data.py:475-480,516-552`; `antigen.py:90-115,498-502,712-722,2795-2823`. `embeddings/esm2` không bắt buộc cho encoder esmc (`data.py:526-534,825-832`).

**ĐÃ XÁC MINH bằng đọc JSON local:** có hai keys train/test, lần lượt 574/144; ví dụ train đầu `["6elu","A"]`, test đầu `["6ktr","C"]`. Không có key val. Đây là kiểm metadata, không eval test. `load_data_split` fallback toàn bộ CSV khi thiếu file, key hoặc lỗi parse (`loading.py:116-142`), nên runner phải parse strict trước, đối chiếu disjointness, không dùng `--split val` CLI.

### 5.2 Subset và train_hash

Thuật toán hiện hành (`prepare_run.py:158-170`):

```python
full = sorted(tuple(x) for x in d["train"])
if len(full) > n_train:
    random.Random(12345).shuffle(full)
    d["train"] = [list(x) for x in sorted(full[:n_train])]
train_hash = hashlib.sha256(json.dumps(chk["train"]).encode()).hexdigest()[:12]
```

Giữ JSON serialization mặc định, thứ tự list và spaces; không tự đổi sang canonical compact JSON vì sẽ đổi hash. `--n-train` đã có; main.py không có cờ N. N thuộc bước chuẩn bị split trước train. Đề xuất validate `1 <= N <= 574` và đủ dữ liệu trước mọi copy. `prepare_run.py:168-169` kiểm length sau cùng nhưng không phải validator N hoàn chỉnh.

N=250 kỳ vọng `82a241897ca0` (`prepare_run.py:30,226-228`), chưa tái tính subset trong phiên này. N khác cần expected hash mới từ manifest đã chốt. Test list phải giữ nguyên cả nội dung/hash, không chỉ số lượng.

**patch_hash:** chỉ tìm thấy literal tham chiếu trong tài liệu/schema; không có code tạo hash gộp tương ứng. `apply_patches.sha()` đọc bytes và lấy SHA256 12 hex riêng từng file. CRLF/LF ảnh hưởng hash bytes. Không thay bằng hash nối hai file tự nghĩ ra và vẫn ghi nhãn `1e855bac91ea`. Cần artifact/thuật toán gốc hoặc quyết định manifest mới được ghi nhận, đồng thời lưu full source blob hashes để kiểm toán.

### 5.3 Cache và cách cấm rebuild

Constructor chỉ dùng exists + force_rebuild để chọn load/build (`data.py:489-497`). Tên không chứa seed/N/hash. `_load_cache_hdf5()` **không lọc membership theo self.antigens**: nó đọc graph trong HDF5 rồi chọn theo y/zero_ratio (`data.py:783-850`). Vì thế đổi split JSON không làm cache tự đúng.

HDF5 attrs: num_samples, radius, threshold, data_split, complete_dataset (`data.py:688-694`). Mỗi `graph_i`: x, pos, rsa, edge_index, edge_attr, y, y_node, embeddings2, covered_indices; attrs center_idx, precision, pdb_id, chain_id, num_nodes (`:752-773`). Guard read-only cần:

- Cả hai file tồn tại, là file hoàn chỉnh và provenance được xác nhận; đúng radius/split/format.
- Kiểm **mọi** group/field bắt buộc, shapes/indices phù hợp, finite values; không chỉ graph cuối. Có thể streaming HDF5 để không giữ toàn graph trong RAM.
- Tổng hợp unique `(pdb_id,chain_id)` từ attrs: train cache thuộc train subset, không giao test; test cache thuộc test list. Nếu thiếu protein phải dừng/xác minh theo protocol, không coi hash stamp đủ.
- Manifest upstream và stamp khớp train_hash; có hash nội dung file cache để nhận diện artifact, không tự viết stamp cho input chưa xác thực.
- Khi mismatch: runner chính thức dừng, không gọi setup xóa cache rồi để train rebuild. Việc sửa/dựng lại cache là bước riêng ngoài 30 run.

Chặn chắc trong worker: override tạm `_build_dataset` và `_save_cache` của `SphereGraphDataset` thành guard ném exception trước khi thực hiện; record các `_load_cache` paths; assert expected load events, không build events. Đây là instrumentation ở runtime bên ngoài source, **chưa được triển khai hoặc duyệt**. Nếu chỉ cho gọi `python main.py` nguyên trạng, preflight files + mount read-only giảm rủi ro nhưng không chứng minh không rebuild: code có thể build trong RAM trước khi lỗi ghi. Thời gian 219/1921 giây là dấu hiệu hạ tầng cũ, không phải ngưỡng portable và chỉ xuất hiện sau load (`trainer.py:131-132`).

Eval không dùng `region_cache` của loader để chạy inference; nó dựng graph tạm từ embeddings/coords/RSA/sphere (`antigen.py:904-952`). Cấm dựng **cache** không đồng nghĩa cấm graph computation cần thiết cho eval. Guard riêng cần cấm recompute coverage và tạo embedding/download PDB khi input thiếu (`antigen.py:503-530,774-784,2812-2827`).

### 5.4 Số graph, antigen và ba loại fingerprint

Cache `num_samples` là số graph trước lọc. Train loader với val true: nạp tất cả nonzero-recall và một phần zero-recall theo zero_ratio/seed; chia protein; undersample riêng train (`data.py:795-859,1229-1239,1243-1314`). Test loader truyền zero_ratio=None, và ở loader hiện tại zero-recall graph không được extend khi điều kiện numeric false (`data.py:798-810,1368-1377`). Do đó số graph test loader cũng không nhất thiết bằng attrs num_samples. Điều này không tự đổi tập protein evaluator vì evaluator đọc split riêng.

Đếm runtime bằng `len(loader.dataset)`; count antigen bằng `extract_antigens_from_dataset(loader.dataset)` (`data.py:1395-1417`). Ghi riêng N cấu hình, số antigen cache, số antigen sau lọc và train/val actual, số graph train/val/test. Không gọi tất cả là n_antigens=250. Có thể n_antigens legacy giữ N cấu hình và thêm các trường actual.

| Fingerprint | Input/seed | Ý nghĩa và giới hạn |
|---|---|---|
| Synthetic hash | 250 keys `1000_A`…; seed 0 | `test_hashseed.py:27-50`; chỉ test cơ chế hashseed, không chứng minh split thật |
| Reference/config split_fp | Danh sách train trong JSON; `list(set(k))`, seed 0, lấy 20% cuối, sort, nối `|`, SHA256 12 hex | `prepare_run.py:210-216`; expected `718d6edf9aee` khi N=250 (`:226-230`) |
| Actual val_split_fp | Protein thực có trong val_loader sau cache filtering, cho seed i | Phải lấy từ loader trong process train, sort IDs rồi cùng hàm digest; so cặp cùng seed và manifest theo seed |

Hai reference/actual không mặc nhiên bằng nhau: nguồn protein và thứ tự xây `set` khác nhau (`prepare_run.py:211-213` so với `data.py:1243-1264`); filtering có thể loại protein, thứ tự insertion/collision cũng cần đo. Không dùng phép chia tự mô phỏng từ JSON như bằng chứng đầu-cuối.

**ĐỀ XUẤT tính actual:** sau khi `Trainer(args)` tạo loader, gọi `extract_antigens_from_dataset(trainer.val_loader.dataset)`, đổi thành `f'{pdb}_{chain}'`, sort, join `|`, SHA256[:12]. Ghi cả danh sách val. Không duyệt shuffled train_loader để đo vì có thể tiêu thụ RNG; chỉ đọc dataset. Khóa expected actual fingerprints cho từng seed bằng bước audit không train, hoặc ít nhất so baseline/BiGRU từng seed và repeat seed0 trong hai process trước run thật. Không gọi lại loader trong cùng process rồi bỏ đi trước Trainer: tốn RAM và tác động RNG.

## 6. Bảy phép kiểm bắt buộc

Tất cả giải pháp bên dưới là **ĐỀ XUẤT**, chưa triển khai. Có thể làm mà không sửa file source nếu chấp nhận worker/instrumentation bên ngoài; CLI thuần không đủ để bảo đảm tất cả trước optimizer step.

| # | PASS / FAIL | Khi nào và điểm lấy bằng chứng | Cách làm ngoài source / cách dừng |
|---|---|---|---|
| 1 Dataset không rỗng | PASS mọi loader yêu cầu có dataset>0, train có batch>0; FAIL thiếu/rỗng/error | Sau loader creation, trước train; `trainer.py:112-137`, `data.py:864-870` | Worker giữ object Trainer hoặc wrap create_data_loader tại binding trong trainer; raise trước `.train()`. Parent kill group nếu worker mất phản hồi. Stdout regex chỉ là phụ, có thể phát hiện quá muộn |
| 2 Train hash | Hash recompute JSON bằng đúng serialization bằng expected manifest; N/IDs/test disjoint đúng | Preflight trước spawn và xác nhận worker; `prepare_run.py:158-170` | Pure stdlib; mismatch abort, không ghi AUPRC. Không dùng literal 250 cho mọi cấu hình |
| 3 Cache membership | Stamp, upstream manifest, cache content IDs/hash/radius/schema đúng; không lẫn test | Preflight HDF5 read-only; `data.py:688-694,765-773`; `prepare_run.py:195-203` | h5py scanner streaming bên ngoài, fail đóng; không tự sửa stamp, không xóa Input |
| 4 Load-only | Expected two cache load events; zero build events; eval assets không thiếu | Trước load và trong constructor/eval; `data.py:489-497`; `antigen.py:774-784` | Worker guard build methods trước Trainer, theo dõi load paths; guard exception loại không bị `except Exception` nuốt nếu cần dừng tức thì. Nếu runtime hooks không được phép: blocker để chứng minh tuyệt đối |
| 5 Threads=2 | `torch.get_num_threads()==2` trong worker sau mọi import và trước train | `trainer.py:22` đặt 12; kiểm lại sau Trainer | Worker import main/trainer rồi `torch.set_num_threads(2)`. Parent setting không truyền sang process. Ghi OMP/MKL=4 và actual=2; fail nếu không đúng |
| 6 Đúng model | Sum params = 4,758,039 base / 5,725,239 bigru; model config use_region_gru đúng | Ngay sau Trainer model creation, trước forward; `RoBep.py:184-189,267-270,497`; `check_dims.py:5` | Kiểm model object, không tạo model thứ hai trong worker để đếm; mismatch raise. Checkpoint reload kiểm config/key/shape đầy đủ trước eval |
| 7 Python/split | Python đúng exact version đã chốt; reference split_fp đúng; actual val_split_fp đúng seed và khớp cặp | Python preflight + sau loader; `prepare_run.py:208-230`; `data.py:1243-1264` | Worker xuất manifest có hashseed, sys.version, actual IDs; parent kiểm. Không ép actual FP giống nhau giữa các seed. Mismatch void và dừng điều tra |

**Nguyên tắc fail:** guard phải chạy trước `.train()`; nếu constructor lỗi thì worker exit nonzero. Parent ghi void_reason, log/checkpoint provenance; không thay AUPRC bằng 0. Những exception bên trong `_load_cache`/eval có thể bị nuốt nên phải kiểm trạng thái sau lời gọi. Hook fail-fast có thể dùng exception riêng kế thừa BaseException để không rơi vào `except Exception`; cần chốt và test bằng mocks, tránh làm mất lỗi gốc.

Checkpoint guard bổ sung: `RoBep.load(strict=True)` chưa đủ để phát hiện missing weights vì hàm merge matched_state vào current_state trước load (`RoBep.py:449-464`). Phải đọc checkpoint và so **exact keys/shapes/config** với model expected; nếu thiếu/mismatch thì fail, không chấp nhận random initialized weights còn sót.

## 7. Schema kết quả và các vấn đề của collect.py

### 7.1 14 trường bắt buộc

Code chỉ kiểm sự hiện diện và vài equality; bảng sau là **kiểu/validation runner đề xuất**, không phải bảo đảm collector hiện đã kiểm (`results/collect.py:18-29,57-88`).

| Trường | Kiểu chuẩn | Nguồn/validation |
|---|---|---|
| commit_sha | string, 40 hex | Chốt là code_commit ghim; lưu repo_head riêng để tránh HEAD chỉ đổi docs làm sai invariant |
| seed | integer, không bool, 0..14 | Cấu hình run |
| branch | string enum base/bigru | Cấu hình + kiểm model thực |
| auprc | number hữu hạn, [0,1] | Best AUPRC checkpoint eval cuối, full precision |
| split_fp | string 12 hex | Đề xuất reference/config seed0; cần xác nhận nghĩa schema |
| train_hash | string 12 hex | Recompute train list theo prepare_run |
| patch_hash | string theo thuật toán đã chốt | Hiện chưa đủ bằng chứng để tính giá trị tham chiếu |
| n_params | integer | Đếm model object thực |
| python_version | string | sys.version.split()[0]; exact version đồng nhất để tương thích collector |
| n_antigens | integer >0 | N cấu hình; thêm actual counts riêng |
| duration_sec | number hữu hạn ≥0 | Parent monotonic; nêu rõ bao gồm train/load/eval hay các phase tách biệt |
| ran_parallel | boolean | false trong thiết kế tuần tự |
| gpu_name | string | GPU thật của worker, không chỉ tên default device0 |
| timestamp | ISO8601 string có offset | Thời điểm hoàn tất theo Asia/Bangkok (+07:00), thêm start/end nếu cần |

Trường bổ sung nên có: schema_version, experiment_id, attempt_id, repo_head, runner_hash, args/config_hash, code_file_hashes, patch_hash_algorithm, dataset/cache manifest hash, val_split_fp, val_ids_path, actual graph/antigen counts, checkpoint_path/hash, raw_results_path, protein_predictions_path/hash, log_path, preflight_path, exit_code, train_duration_sec, eval_duration_sec, peak_ram_rss_bytes, peak_vram_process_bytes, peak_cuda_allocated_bytes, peak_cuda_reserved_bytes, monitor_interval_sec, monitor_method, monitor_samples, cpu_threads, torch_version, torch_geometric_version, esm_version, numpy_version, sklearn_version, cuda_runtime, driver_version, gpu_uuid.

Các extra keys được collector giữ nguyên khi json.dumps(r) (`:99`). Không đặt trạng thái pending/in_progress trong `results/runs/`: ngoài void, collector sẽ coi chúng như run hoàn tất hoặc lỗi thiếu trường (`:53-60`).

### 7.2 Những vấn đề đã xác minh bằng đọc code

| Nghi vấn | Kết quả |
|---|---|
| split_fp invariant giữa mọi seed? | **Có**, `INVARIANT` có split_fp (`:25-26,85-88`). Hợp lý nếu là reference seed0, sai nếu chứa actual fingerprint từng seed |
| Đủ 15 cặp? | **Không**. Chỉ xét seed đã xuất hiện trong runs; không so set(range(15)), không kiểm tổng=30 (`:90-94`). Một cặp duy nhất vẫn đi tới dòng in “Du 15 cap” (`:120`) |
| Range/type seed? | Không validator; `int(seed)` chỉ dùng dựng filename rồi giữ seed nguyên bản (`:63,79,93`). Có thể crash nếu sai type |
| AUPRC hữu hạn/[0,1]? | **Không**: chỉ required field, không đọc giá trị auprc để kiểm; JSON mặc định còn có thể nhận NaN |
| Mới xong base seed0? | In incomplete, vẫn ghi JSONL, trả 1 (`:96-118`) |
| Mới xong một số cặp đủ? | Có thể trả 0 dù chưa đủ 15 cặp, nếu không có problem khác |
| Void? | Bỏ qua trước required/schema; thiếu void_reason chỉ dùng text mặc định (`:53-55`). Không coi void là problem. Chỉ toàn void có thể trả 0 và output rỗng |
| Ghi file khi invalid? | Vẫn append các record sai branch/params/name, rồi ghi output trước kiểm problems (`:62-74,96-115`) |
| Atomic output? | Không: mở OUT bằng `w`, overwrite trực tiếp (`:97-99`) |
| Có đủ bootstrap trong JSONL? | Không theo 14 trường; cần artifacts protein CSV/sidecar. Evaluator đã cung cấp arrays |
| Robust input? | Chỉ catch JSONDecodeError; JSON root không phải dict, seed sai type, invariant unhashable có thể crash (`:46-88`) |

**ĐỀ XUẤT, không sửa collector:** parent có strict validator riêng. Sau mỗi JSON đã commit atomic, gọi collector subprocess để cập nhật bản tổng hợp. Không coi return 1 là run thất bại nếu independent validator xác định chỉ còn cặp chưa đủ; đồng thời không bỏ qua return 1 vô điều kiện. Return 0 cũng không chứng minh đủ 30. Chỉ publish phân tích cuối nếu exact 30 keys đều success, invariants đúng, actual fingerprints matched theo seed, raw artifacts đủ. Sau này có thể xin chốt sửa collector riêng, nhưng chưa thực hiện.

### 7.3 Durability và resume

**ĐỀ XUẤT:** ghi JSON/sidecar vào temporary file trong cùng directory → flush → fsync → `os.replace` → fsync directory trên Linux. `allow_nan=False`. Chỉ ghi success JSON cuối cùng sau khi checkpoint/raw arrays/summary/log manifest đã hoàn tất và kiểm hash. Log append, định kỳ flush; JSONL là sản phẩm tái tạo, JSON riêng mới là nguồn chính.

Mỗi attempt lưu artifacts ở folder riêng; `results/runs/base_seed00.json` là record canonical. Void vẫn theo `{status:'void',void_reason:'...'}`, thêm seed/branch/attempt/path nếu muốn. Retry không được xóa bằng chứng cũ: archive attempt và void manifest ngoài glob `runs/*.json`, rồi mới thay canonical record bằng kết quả lần mới. Không retry dựa trên AUPRC thấp.

Resume đọc exact keys 0..14×branches, kiểm schema/provenance/artifact hash; chỉ skip success hoàn chỉnh. Pending training checkpoints nằm trong manifest trạng thái ngoài runs; chưa có test AUPRC thì **không tạo success JSON giả**. Run ngắt giữa epoch phải khởi động lại cùng seed như attempt mới; checkpoint save thiếu optimizer/RNG nên không tuyên bố epoch resume tương đương (`RoBep.py:401-407`). Nếu train đã hoàn tất và manifest phase có checkpoint hash hợp lệ, có thể chỉ làm phase eval khi được mở khóa.

Atomic writes không bảo vệ mất cả `/kaggle/working` khi phiên biến mất. Cần xuất/download/persist artifacts giữa phiên theo chính sách Kaggle đã kiểm tra trực tiếp; đây là điều kiện vận hành chưa được xác minh, không có guarantee từ repo.

## 8. Môi trường Kaggle

### 8.1 Dữ kiện và giới hạn xác minh

**DO NGƯỜI DÙNG CUNG CẤP, chưa kiểm trực tiếp:** Python 3.13.16, torch 2.11.0+cu130, hai T4 mỗi GPU 15.360 MiB, RAM khả dụng ~29 GiB, working ~20 GB; chưa có PyG/esm. Data Input `/kaggle/input/datasets/trantai2103/robep-data`; Notebook Input `/kaggle/input/notebooks/trantai2103/notebook4c18480e00` có region_cache/env.json nhưng chưa biết provenance.

Không chạy train/eval/cache build, pip install hoặc các script project trong phiên phân tích. Chỉ đọc source/metadata; thông tin package online dưới đây không thay thế smoke test Kaggle.

### 8.2 Dependency từ imports và đường chạy

| Dependency | Mức độ | Bằng chứng |
|---|---|---|
| torch | Bắt buộc; giữ bản đang có | `main.py:8`; `trainer.py:11-12` |
| torch-geometric | Bắt buộc data/batch/model | `data.py:11-12`; `RoBep.py:7-8` |
| torch-scatter | **Bắt buộc trực tiếp**, dù PyG nói optional nói chung | `RoBep.py:6`; `EGNN.py:4`; `pooling.py:1` |
| numpy, pandas, h5py, tqdm | Bắt buộc import và dữ liệu/eval | `data.py:1-18`; `results.py:1-4`; `loading.py:2,8,11-12` |
| scikit-learn | Bắt buộc metrics | `metrics.py:3-13`; `results.py:4` |
| matplotlib, prettytable | Bắt buộc imports/history/params | `trainer.py:8`; `RoBep.py:2` |
| PyYAML | Bắt buộc import loading, dù đường train có thể không dùng YAML | `loading.py:4` |
| esm, biotite, biopython, cloudpathlib, py3Dmol, scipy | Bắt buộc chuỗi import evaluator/AntigenChain kể cả train | `trainer.py:16`; `results.py:8`; `antigen.py:12,18-30` |
| torch-cluster / pyg-lib | Không thấy bắt buộc cho đường sphere đang dùng: create_graph_data tạo fully connected edges; radius_graph chỉ được gọi trong create_graph_data_full | `data/utils.py:12,113,164-179,232-235`; `antigen.py:939` |
| torch-sparse, torch-spline-conv | Chưa thấy call trực tiếp cần cho path này; chỉ cài nếu imports/operator smoke xác nhận cần | Source model/data đã truy vết |
| torchvision, torchaudio, torchtext, torchmetrics, torch-optimizer, seaborn, notebook, ipykernel | Có trong requirements, không thấy là dependency trực tiếp của train/eval path; transitive của esm phải để resolver kiểm | `requirements.txt:8-31`; optimizer thật `trainer.py:165,202` |
| psutil, nvidia-ml-py | Đề xuất cho runner monitor, chưa phải dependency project hiện có | Thiết kế mới ở mục 9 |

### 8.3 Lệnh cài đặt đề xuất — không thực thi

Đã tra nguồn chính thức: [PyG installation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) liệt kê torch 2.11/cu130; [wheel index](https://data.pyg.org/whl/torch-2.11.0%2Bcu130.html) có torch_scatter 2.1.2 cho cp313 Linux và pt211cu130. Đây là bằng chứng có wheel, chưa chứng minh driver/operator trên T4 của notebook hoạt động.

[Metadata PyG 2.8.1](https://pypi.org/pypi/torch-geometric/2.8.1/json) và [metadata esm 3.2.1.post1](https://pypi.org/pypi/esm/3.2.1.post1/json) là nguồn kiểm versions ứng viên theo brief. Chưa pin toàn bộ transitive dependencies; cần resolve trước và freeze sau smoke test.

Ví dụ chạy ở Kaggle trong giai đoạn setup tương lai, constraints bên ngoài repo source:

```bash
# File keep-torch.txt chỉ chứa: torch==2.11.0+cu130
python -m pip install --dry-run -c /kaggle/working/keep-torch.txt \
  'torch-geometric==2.8.1' 'esm==3.2.1.post1' \
  numpy scipy pandas scikit-learn h5py matplotlib tqdm prettytable \
  PyYAML biopython biotite cloudpathlib py3Dmol psutil nvidia-ml-py

# Sau khi xem kế hoạch resolver không thay torch/CUDA stack:
python -m pip install -c /kaggle/working/keep-torch.txt \
  'torch-geometric==2.8.1' 'esm==3.2.1.post1' \
  numpy scipy pandas scikit-learn h5py matplotlib tqdm prettytable \
  PyYAML biopython biotite cloudpathlib py3Dmol psutil nvidia-ml-py

python -m pip install --no-deps --no-index --only-binary=:all: \
  'torch-scatter==2.1.2+pt211cu130' \
  -f https://data.pyg.org/whl/torch-2.11.0+cu130.html

python -m pip check
# Chọn một: PYTHONPATH=<repo>/src hoặc install --no-deps -e <repo>
```

Đây là **candidate setup**, không phải lockfile đã chứng minh. Constraint bắt resolver dừng khi xung đột thay vì hạ/nâng torch. Không thêm `--upgrade` toàn môi trường. Không cài gói compiled từ source khi wheel không khớp mà chưa điều tra. Không dùng requirements cũ hoặc install.sh máy móc.

Sau setup cần imports, torch-scatter CPU/CUDA, model forward giả của hai nhánh, GRU test, version snapshot và pip freeze. Nếu muốn chạy path `create_graph_data_full`, backend radius_graph phải được kiểm theo version PyG; không lấy hướng dẫn package mới áp ngược cho path hiện tại. Mọi smoke đều dùng dữ liệu giả, không test thật.

### 8.4 Bố trí disk và Input

**ĐỀ XUẤT ưu tiên tiết kiệm dung lượng:** `<repo>/data` là thư mục writable thật; copy riêng epitopes để sửa train split; symlink từng thư mục lớn (`embeddings`, `coords`, `rsa`, `pdb`, `antigen_sphere`) đến Dataset Input đã audit. `region_cache` local là thư mục metadata nhỏ có stamp, và link folder/file HDF5 đến Notebook Input **sau xác minh**. Copy `species.json` vào work và kiểm đủ entry; không symlink nguyên data rồi ghi data_splits vào input.

`get_species()` gọi `load_species()` trước khối try (`antigen.py:96-100`): thiếu species.json có thể làm evaluator bỏ protein sau khi đã append arrays tổng. Entry thiếu kích hoạt requests tới RCSB và ghi lại species.json (`antigen.py:101-112`; `tools.py:14-32`). Nếu muốn eval offline/read-only, phải chuẩn bị đủ metadata này; `requests` là dependency của nhánh fallback, không chỉ dựa vào việc PDB đã có.

Không chạy `prepare_run.main()` lên cây symlink đã dựng: copytree/rmtree/check_cache có hành vi ghi/xóa (`prepare_run.py:132-144,195-206`). Phương án tận dụng nguyên script là copy dữ liệu gốc một lần (~3,31 GB theo brief) vào `<repo>/data`, rồi mới gắn cache read-only; chưa biết dung lượng thực cần đo. Tuyệt đối tránh copy cache ~10 GB nhiều lần vào working ~20 GB.

Eval assets phải đủ sẵn, gồm đúng radius key, vì read-only symlink không ngăn computation fallback trước lỗi ghi. Chưa biết Notebook Input có stamp/env đúng, h5 đầy đủ, train membership đúng, radius 18 hay 18.0; đây là blocker, không thể xác nhận từ local.

Hai T4 không giải quyết RAM: dựa số đo brief ~15,4 GiB/run, hai run có thể vượt ~29 GiB; đây là **ước lượng**, chưa đo notebook hiện tại. Chọn sequential theo yêu cầu, một GPU device0, ran_parallel=false. Cần dự trù disk checkpoints/logs/plots/artifacts và persistence qua phiên; không tự xóa best checkpoints để tiết kiệm dung lượng.

## 9. Thiết kế Experiment Runner đề xuất

### 9.1 Cấu trúc tối giản

Không tạo các file sau trong nhiệm vụ hiện tại; đây là thiết kế:

```text
runner.py                  # parent + subcommand worker/preflight/dry-run/mock
experiment_config.json     # N, expected manifests, seeds, policy, paths
runner_state/<run>/...     # phase/attempt manifests, logs, resource samples
results/runs/*.json        # canonical kết quả thật/void
results/artifacts/<run>/   # predictions, manifests, raw eval, checkpoint refs
```

Parent không import torch/model để giảm RAM và tránh RNG/CPU side effects. Mỗi run dùng process mới, `sys.executable` cố định, env hashseed trước interpreter startup; argv là list, không ghép shell. Pin runner hash và mọi hooks cùng experiment manifest, vì SHA ghim chỉ khóa source model chứ không khóa hành vi wrapper.

Worker import parser/Trainer, đặt threads=2 sau import, gọi set_seed đúng như main, tạo Trainer đúng một lần, kiểm model/loaders trước train. Không tạo model dư hoặc duyệt DataLoader ngẫu nhiên để kiểm. Giữ nguyên loss/optimizer/early-stop/val k logic.

### 9.2 Chính sách đánh giá cuối — cần xác nhận

**ĐỀ XUẤT mặc định:** hai phase. Phase A train toàn bộ 30 run và lưu checkpoint/manifests; chặn hai test calls sẵn có. Phase B khi tất cả checkpoint/config đã khóa, đánh giá từng best AUPRC checkpoint, lưu JSON cuối sau mỗi eval. Training-progress được lưu sau mỗi train trong state, không giả auprc để thỏa schema.

Cơ chế chặn ngoài source: wrap binding `bce.utils.trainer.evaluate_model`, vẫn cho custom val-antigens trong `_find_optimal_k`, nhưng khi caller yêu cầu test thì ghi event deferred và không gọi evaluator. Hai vị trí test hiện không đọc kết quả trả về (`trainer.py:334-356`), nên wrapper có thể trả sentinel None ở đó; **không đưa sentinel vào metric/run JSON**. Đây là thay đổi điều phối runtime cần trưởng nhóm chốt, không tự coi là không ảnh hưởng chỉ vì file không đổi. Lựa chọn khác là cho train tự eval ở cuối từng run, khóa kết quả không xem cho đến cuối; cách hiểu “test chỉ dùng báo cáo cuối” này cũng cần xác nhận.

Nếu không chấp nhận hooks và vẫn yêu cầu tuyệt đối không test trong train, source hiện tại không có API đáp ứng: **blocker**. Không kill process khi thấy dòng stdout trước eval để giả lập train thành công vì race và exit status không tin cậy.

Khi phase cuối gọi evaluator: dùng exact best AUPRC path/hash, strict checkpoint audit, k=7, radius=18.0, antigens test list đã xác nhận, save_results=False rồi lưu artifacts rõ tên. Chọn threshold=None nếu đã thống nhất dùng threshold best AUPRC; ghi policy trong manifest. Không đánh giá best MCC để chọn giữa hai checkpoint theo test.

### 9.3 Monitor tài nguyên

Parent lấy RSS của worker và descendants định kỳ (ví dụ 0,5–1 giây), sum ở cùng timestamp rồi lấy max; ghi sample interval và gọi là **sampled peak process-tree RSS**, không tuyên bố peak tuyệt đối. Shared pages có thể bị đếm trùng; có thể ghi thêm PSS khi API hỗ trợ. RAM toàn hệ thống là chỉ số khác, lưu available/min riêng.

VRAM lấy NVML theo GPU UUID và PID cây tiến trình; tổng per-process sử dụng tại mỗi sample, không lấy toàn GPU đang shared làm số của run. Nếu API không hỗ trợ per-process thì null + reason hoặc fail theo policy, không ghi 0. Worker có thể xuất torch.cuda.max_memory_allocated/reserved sau reset_peak_memory_stats và synchronize đúng device; đó là PyTorch allocator peak, không thay thế process VRAM.

Thời gian dùng monotonic, tách load/train/final_eval và tổng. Theo dõi cả giai đoạn load và eval, không chỉ epoch. Nếu parent nhận interrupt/timeout/OOM: terminate process group, chờ ngắn, kill descendants còn lại, lưu last samples/exit code/reason và attempt state. Nếu cả máy chết, parent không thể ghi void ngay; resume phát hiện stale running manifest rồi ghi interrupted.

## 10. Pseudocode

Pseudocode là thiết kế, không phải code runnable hay runner đã triển khai. Mọi helper strict/hook/atomic dưới đây cần viết mới; lời gọi model giữ source ghim.

```text
PARENT(config, mode):
    read config; validate seeds == [0..14], branches == [base,bigru]
    require N, expected train/test/cache hashes, patch provenance,
            exact Python version, reference FP, per-seed FP policy,
            thread=2, radius=18, k=7, sequential, evaluation policy
    record repo HEAD and pinned source commit
    check pinned->HEAD and HEAD->worktree/index for src/ and main.py
    reject unexpected untracked source; hash runner/config
    if dry-run:
        only print planned argv, env, paths, checks and unresolved blockers
        do not import bce, construct Trainer, load cache or invoke eval
        return
    if mock:
        route all process/data/metric/storage adapters to isolated fake workspace
        never emit canonical results/runs records or access real test
        test failure/resume/atomic/provenance cases; return

    validate setup manifest and environment; require no unresolved blockers
    validate strict splits, subset hash, unchanged test list, disjoint IDs
    validate official Input cache provenance, HDF5 contents and stamp read-only
    validate all raw eval assets, radius keys, output disk and RAM headroom
    load and reconcile state; acquire single-writer experiment lock
    for seed in 0..14:
        for branch in [base,bigru]:
            if canonical success exists:
                verify schema + artifacts + config/source hashes; skip if valid
                otherwise stop for conflict; never overwrite valid differing data
            if valid TRAIN_COMPLETE state exists:
                queue exact checkpoint for final eval; continue
            archive previous failed attempt metadata if retry policy permits
            create unique attempt_id and RUNNING manifest atomically
            argv = worker train using exact main args and attempt timestamp
            env = PYTHONHASHSEED=0, OMP=4, MKL=4, bytecode off, fixed import path
            start child process group, stdout/stderr log and resource monitor
            wait with monitoring; drain log concurrently to avoid pipe deadlock
            on guard failure/timeout/exit != 0:
                stop descendants; save failure artifacts and canonical void
                call collector; independently classify partial/error
                stop experiment on invariant/environment failures
                retry same seed only under predefined infrastructure retry policy
            on exit == 0:
                verify worker preflight evidence and exact checkpoint artifact
                save TRAIN_COMPLETE state with resource peaks and checkpoint hash
                persist/export artifacts for session durability

    require 30 training states checked; lock checkpoint map and config
    require final-test phase released according to agreed policy
    for seed in 0..14:
        for branch in [base,bigru]:
            skip already validated canonical success
            start final-eval worker with exact checkpoint, monitor entire process
            if nonzero or invalid output: persist void/reason, stop or predefined retry
            validate full test ID set, label/length alignment, finite raw probabilities
            recompute pooled average_precision_score; compare full precision summary
            verify matching labels across branches/seeds; save per-protein artifacts
            atomic-write canonical JSON only after all dependent files are durable
            call python results/collect.py as subprocess
            independent validation distinguishes expected incomplete from actual errors
            persist/export completed artifacts
    require exact 30 unique successful keys, paired actual fingerprints,
            expected invariants and valid bootstrap arrays
    call collector; require strict final validator PASS; expose summary for analysis

TRAIN WORKER:
    verify environment before importing project; install build guards as appropriate
    import main and trainer modules; verify actual module paths
    torch.set_num_threads(2); assert actual threads == 2
    parse exact main argv; set_seed(args.seed)
    install cache-build guards/load-event instrumentation before Trainer(args)
    install evaluate_model gate at trainer module binding (val allowed, test deferred)
    instantiate Trainer(args) once
    verify all nonempty datasets/batches, cache events, IDs, actual val fingerprint
    verify n_params and use_region_gru from this model; verify threads again
    write preflight evidence atomically; reset CUDA peak counters if configured
    call trainer.train() with source epoch logic unchanged
    verify deferred test events follow expected policy; no true test eval occurred
    verify exact best_auprc_model.bin exists and checkpoint config/keys/shapes
    persist worker completion metadata; exit 0
    any failure => nonzero; never invent auprc

FINAL EVAL WORKER:
    verify checkpoint hash/config/exact state keys and shapes before inference
    import modules, set threads=2; enforce no missing-data generation
    call evaluate_model(exact_path, device_id=0, radius=18.0, k=7,
                        threshold=agreed_policy, split='test',
                        antigens=validated_test_pairs, save_results=False)
    collect result.probability_metrics.auprc and result.protein_results
    guard against skipped proteins, inconsistent counts and hidden region errors
    serialize full-precision arrays and metrics to attempt files atomically
    exit 0 only if all completeness checks pass
```

**Mock cases cần có:** sai branch/params; missing/empty/corrupt cache; cache yêu cầu build; hash mismatch; staged source change; thread12; actual fingerprint khác cùng seed; thiếu protein eval; NaN/out-of-range probabilities/AUPRC; checkpoint best thiếu; JSON ghi dở; parent/child interrupted; duplicate/retry; collector partial pair/partial complete pairs/all void; resume không chạy lại success; dry-run không import Trainer và không mở test. Fake artifacts phải nằm riêng và ghi rõ mock; không đưa vào report khoa học.

## 11. Blocker và những điểm cần xác nhận

| Ưu tiên | Blocker / quyết định | Cần ai hoặc bằng chứng nào |
|---|---|---|
| P0 | N train chính thức và train_hash | Trưởng nhóm chốt trước run đầu; kiểm đủ assets nếu tăng N |
| P0 | Provenance cache Notebook Input chưa xác nhận | env/stamp, hash files, HDF5 membership/radius/integrity thực trên Kaggle |
| P0 | Thuật toán patch_hash tổng hợp không có trong repo | Notebook/script gốc tạo `1e855bac91ea`, hoặc manifest version mới được chốt |
| P0 | Test tự eval trong train trái yêu cầu trì hoãn | Chốt gate runtime/two-phase; nếu không cho hooks thì chưa chạy |
| P0 | Thread=12 trong source vs yêu cầu=2 | Chốt worker đặt 2 sau import và record runner hash |
| P0 | Nghĩa split_fp/reference vs actual | Chốt với trưởng nhóm/người C; không sửa collector âm thầm |
| P0 | Validation thật chưa có bằng chứng tái lập đầu-cuối | Repeat seed0 hai process và lưu actual IDs; manifest theo seed |
| P1 | `r18` vs `r18.0`, eval input read-only | Kiểm HDF5 keys thật, tránh fallback tự dựng coverage |
| P1 | Hidden skipped regions/proteins, permissive checkpoint load | Thiết kế strict observation/guard và smoke kiểm fidelity |
| P1 | `measure_ram.py` thiếu | Cung cấp file gốc hoặc chốt monitor mới |
| P1 | Environment/cuda ops/persistence/disk | Kiểm trực tiếp Kaggle; session không phải môi trường local |
| P1 | Threshold secondary metrics | Chốt checkpoint threshold hay legacy best MCC; AP không thay nhưng voting có thay |
| P1 | Failure/retry và phase duration definitions | Chốt số attempt, stop policy, cách báo cáo thời gian và peak |

Không dừng ở các số đo/cảnh báo cũ để suy ra runtime đã đúng. Đặc biệt không dùng `measure_r18.log` như một run chính thức (`plan.md`, mục 12; `BRIEF_Nhat_update.md`, mục 2.8).

## 12. Trích đoạn source code cần thiết để triển khai

Các đoạn dưới đây là nguyên văn những dòng được chỉ ra; chỉ bỏ phần không liên quan giữa các đoạn, không phải bản vá.

### 12.1 Thread và điểm tạo loader

`src/bce/utils/trainer.py:22`:

```python
torch.set_num_threads(12)
```

`src/bce/utils/trainer.py:112-128`:

```python
            data_loaders = create_data_loader(
                radii=args.radii,
                batch_size=args.batch_size,
                undersample=args.undersample,
                zero_ratio=args.zero_ratio,
                seed=args.seed,
                use_embeddings2=use_embeddings2,
                val=use_val_split,
                verbose=False
            )
            
            if use_val_split:
                self.train_loader, self.val_loader, self.test_loader = data_loaders
                print(f"[INFO] Using separate validation set (8:2 split from train)")
            else:
                self.train_loader, self.test_loader = data_loaders
                self.val_loader = self.test_loader
```

### 12.2 Chọn checkpoint và các test calls

`src/bce/utils/trainer.py:277-282`:

```python
                # Save best AUPRC model
                if current_auprc > best_val_auprc:
                    best_val_auprc = current_auprc
                    print(f"[INFO] New best AUPRC: {best_val_auprc:.4f} - Model saved")
                    self.model.save(self.best_auprc_model_path, threshold=val_metrics['threshold'])
                    improved = True
```

`src/bce/utils/trainer.py:334-356`:

```python
        results = evaluate_model(
            model_path=self.best_auprc_model_path,
            device_id=self.args.device_id,
            radius=self.args.radius,
            threshold=self.best_threshold,
            k=optimal_k,
            verbose=True,
            split="test",
            encoder=self.args.encoder
        )
        
        print("="*80)
        print(f"\n[INFO] Evaluating best MCC model on test set (k={optimal_k})...")
        results = evaluate_model(
            model_path=self.best_mcc_model_path,
            device_id=self.args.device_id,
            radius=self.args.radius,
            threshold=self.best_threshold,
            k=optimal_k,
            verbose=True,
            split="test",
            encoder=self.args.encoder
        )
```

`src/bce/utils/trainer.py:801-803`:

```python
        val_antigens = extract_antigens_from_dataset(self.val_loader.dataset)
        
        k_values = list(self.args.k_list)
```

### 12.3 Load/build và split thật

`src/bce/data/data.py:489-497`:

```python
        if self.cache_file.exists() and not force_rebuild:
            if verbose:
                print(f"Loading cached dataset with radius {self.radius} from {self.cache_file}")
            self._load_cache()
        else:
            if verbose:
                print(f"Building complete dataset with radius {self.radius} for {data_split} split...")
            self._build_dataset()
            self._save_cache()
```

`src/bce/data/data.py:1254-1264`:

```python
        protein_keys_list = list(protein_keys)
        total_proteins = len(protein_keys_list)
        train_proteins_count = int(0.8 * total_proteins)
        
        # Set random seed for reproducible split
        torch.manual_seed(seed)
        random.seed(seed)
        random.shuffle(protein_keys_list)
        
        train_proteins = set(protein_keys_list[:train_proteins_count])
        val_proteins = set(protein_keys_list[train_proteins_count:])
```

### 12.4 Fingerprint reference của setup

`prepare_run.py:210-216`:

```python
    _code = ("import json,random,hashlib,sys;"
             "k=[f'{a}_{b}' for a,b in json.load(open(sys.argv[1]))['train']];"
             "l=list(set(k));random.seed(0);random.shuffle(l);"
             "print(hashlib.sha256('|'.join(sorted(l[int(0.8*len(l)):])).encode()).hexdigest()[:12])")
    split_fp = subprocess.run([sys.executable, "-c", _code, p], capture_output=True,
                              text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": "0"}).stdout.strip()
```

### 12.5 Residue alignment, arrays và metric

`src/bce/utils/results.py:78-85`:

```python
            for idx in range(len(antigen_chain.residue_index)):
                residue_num = int(antigen_chain.residue_index[idx])
                
                # True label
                true_binary.append(1 if residue_num in true_epitopes else 0)
                
                # Predicted probability
                predicted_probs.append(results['predictions'].get(residue_num, 0))
```

`src/bce/utils/results.py:137-138` (hai trường trong protein record):

```python
                'true_epitopes': true_binary,
                'predicted_probabilities': predicted_probs
```

`src/bce/utils/metrics.py:95`:

```python
            metrics['auprc'] = average_precision_score(labels, preds)
```

`src/bce/utils/results.py:188-195`:

```python
    results = {
        'probability_metrics': prob_metrics,
        'voted_metrics': vote_metrics,
        'predicted_metrics': pred_metrics,
        'overall_stats': overall_stats,
        'protein_results': protein_results,
        'threshold': threshold
    }
```

### 12.6 Collector thiếu kiểm đủ seed

`results/collect.py:90-99`:

```python
    # ghep cap: moi seed phai co ca hai nhanh
    by_seed = {}
    for _, r in runs:
        by_seed.setdefault(r.get("seed"), set()).add(r.get("branch"))
    incomplete = sorted(s for s, b in by_seed.items() if b != {"base", "bigru"})

    runs.sort(key=lambda t: (t[1]["branch"], t[1]["seed"]))
    with OUT.open("w") as fh:
        for _, r in runs:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
```

## 13. Checklist công việc còn lại

- [ ] Chốt N, exact Python/library environment, expected train/test/cache hashes.
- [ ] Lấy thuật toán/artifact patch_hash gốc; không điền một hằng số chưa kiểm chứng.
- [ ] Xác minh Notebook Input là cache chính thức, đủ files/groups/IDs, không lẫn test.
- [ ] Chốt split_fp là reference; thêm actual val_split_fp theo seed, test tái lập trên loader thật.
- [ ] Chốt worker đặt thread2 sau import và gate test evaluations; ghi runner hash/policy.
- [ ] Kiểm `r18`/`r18.0`, embeddings/coords/RSA/PDB/coverage đủ để không tự sinh dữ liệu.
- [ ] Hoàn thiện schema với người C: resource fields, version fields, artifact paths, duration policy.
- [ ] Tận dụng prepare_run một lần hoặc viết setup adapter symlink; không copy cache lặp.
- [ ] Viết parent/worker guards và monitor, atomic persistence, strict result validator, resume/attempt archive.
- [ ] Kiểm dependency/import/CUDA operators/model trên tensor giả ở Kaggle; không dùng test thật để debug.
- [ ] Mock failure/dry-run/resume; collector partial handling và exact 30-key final validation.
- [ ] Kiểm checkpoint integrity và đầy đủ per-protein arrays, raw finite values, pooled AP nhất quán.
- [ ] Bàn giao hướng dẫn chạy, persistence qua phiên và xử lý failure; chỉ chạy thật sau khi các blocker được giải quyết.

**Phạm vi thực hiện phiên này:** chỉ đọc và phân tích; tạo duy nhất `EXPERIMENT_RUNNER_ANALYSIS.md`. Không triển khai runner, không sửa source/config/plan, không cài dependency, không train, không eval test, không dựng cache, không tạo run JSON giả.

**Kiểm tra cuối:** `git diff --name-only HEAD` rỗng; diff HEAD đối với source/config/tài liệu đã có không có thay đổi. Báo cáo tồn tại trên filesystem nhưng đang bị `.gitignore:1` (pattern `*`) ignore, nên không xuất hiện trong `git status`. Không sửa `.gitignore`, không stage/commit file nào.
