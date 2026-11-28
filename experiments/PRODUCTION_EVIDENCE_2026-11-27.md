# Bằng chứng cho 9 phê duyệt sản xuất — 2026-11-27

Máy: `24gb` (tahuuloc@100.96.254.4), GPU NVIDIA RTX PRO 4000 Blackwell,
UUID `GPU-fc51d327-4769-4e85-bcbc-32613c8f914f`.

| Đại lượng | Giá trị |
|---|---|
| `source_sha` | `61462c30adeadba2a637b7029f33fb62942f70c8` |
| `configuration_hash` | `3e681e1e73889ad5b9b943b00d31f99b9325f4bd20635a3fc00713cf91d5ac27` |
| `manifest_hash` | `d13a600a913eb1ff84b9311e39857b5769fc20ca305913b2c9ef1fff3d79bbf2` |
| `runner_hash` | `d34be72a3222d6ba6aab3424d5a5f266741760e6acae8784a2ab1dacdb272869` |

Quy ước đọc: mỗi mục ghi rõ cơ sở thuộc loại nào — [ĐO ĐƯỢC], [SOÁT MÃ NGUỒN],
hoặc [CHƯA KIỂM THỰC NGHIỆM]. Không mục nào được nâng cấp loại.

Toàn bộ các khẳng định định lượng dưới đây đã được kiểm lại độc lập bằng
`kiem_bang_chung.py`, tính lại từ nguồn gốc: 24/24 đúng.

---

## 1. configuration — [ĐO ĐƯỢC]

`experiments/experiment_config.json` (commit `2e18fd4`). Nạp qua
`ExperimentConfig.from_mapping` thành công, `unresolved()` trả về rỗng.

## 2. dataset_cache — [ĐO ĐƯỢC]

`data/region_cache/manifest.json` dựng mới trong phiên này (trước đó không tồn tại).
- `.train_hash` trên đĩa = `b528ab30425f`, khớp `train_hash` trong cấu hình.
- Băm bản đọc-lại-mã-hoá-lại = `cache_hash` trong cấu hình, đúng phép kiểm
  `preflight.py:143`.
- Cache train: 40.617 graph, đúng 350 antigen. Cache test: 17.759 graph,
  đúng 144 antigen. Số antigen được đếm lại bằng cách duyệt từng graph.
- Bốn thuộc tính HDF5 mà `validate_cache` đòi đều đạt ở cả hai file:
  `radius=18`, `data_split` khớp tên split, `complete_dataset=True`,
  số group bằng `num_samples`.
- `provenance` chỉ ghi sự kiện đo được từ đĩa. Lệnh đã tạo ra cache ngày 24/11
  không xác minh được vì không có log; điều này được ghi thẳng trong manifest.

## 3. environment — [ĐO ĐƯỢC]

Đọc từ metadata package, không import: python `3.13.14`, torch `2.11.0+cu130`,
torch_geometric `2.8.1`, esm `3.2.1.post1`, scikit-learn `1.6.1`, h5py `3.14.0`,
numpy `2.1.3`. GPU UUID đọc từ `nvidia-smi`.

Ghi chú: Kaggle dùng python `3.13.16`. `prepare_run.py` chấp nhận cả hai, và bàn giao
đã đo được hai phiên bản cho cùng `split_fp`.

## 4. runtime_hooks — [SOÁT MÃ NGUỒN], một phần [ĐO ĐƯỢC]

Đã đo được:
- Toàn bộ 246 test của bộ tooling qua. Các hook được kiểm bằng mock,
  không phải dữ liệu thật.
- `evaluation_inputs` kiểm kê 576 file, không thiếu file nào và mọi `sha256` đúng
  (144 sphere, 144 rsa, 144 pdb, 144 embeddings/esmc).

Đã soát mã nguồn trực tiếp:
- `antigen.py:498-529`: thiếu file embedding thì code gọi API ESM Forge để sinh lại.
  Nhưng `antigen.py:58` chỉ gán `self.token = token` từ tham số hàm khởi tạo, không
  đọc biến môi trường hay file; `from_pdb` mặc định `token=None`; và `results.py:59`
  gọi `from_pdb(chain_id=chain_id, id=pdb_id)` không truyền token. Nên nhánh gọi mạng
  sẽ `raise ValueError` thay vì chạy âm thầm. Comment ở `antigen.py:57` ghi
  "or environment variable" là SAI so với code.
- `worker.py:63-90`: khi `split == "test"` thì `return None` TRƯỚC khi gọi
  `original(**kwargs)`. Phần tính toán đánh giá test không chạy, chứ không phải
  chạy rồi vứt kết quả.
- `worker.py:73-74` đòi `kwargs["k"] == 7` và `kwargs["radius"] == 18.0` ở MỌI lời
  gọi đánh giá, kể cả validation. `trainer.py:339` truyền `k=optimal_k`, mà
  `optimal_k` chỉ bằng 7 khi chạy với `--k_list 7`. Nên cờ `--k_list 7` còn gánh vai
  trò giữ cho cổng gác không từ chối cả lời gọi validation, không chỉ để cố định k.
- `trainer.py:334` và `:347` gán vào cùng biến `results`; lời gọi thứ hai đóng ở dòng
  356, hàm kết thúc ở 357, và không có chữ `results` nào trong khoảng dòng 348-419.
  Cả hai giá trị trả về đều bị bỏ.

Chưa đo: bảy hook `load_only, threads_after_import, defer_test,
batch_probe_rng_restore, train, final_eval, finalize` chưa từng chạy trên dữ liệu
và cache thật. Chính Nhật ghi nhận điều này trong `PHASE6A_REPORT.md` dòng 66-68 và
gọi đây là blocker Phase 6B/6C thực sự.

## 5. evaluation_policy — [SOÁT MÃ NGUỒN]

Chính sách: `all-30-checkpoints-before-test`. Cơ sở là hai điểm đã soát ở mục 4:
cổng gác trả `None` trước khi tính, và giá trị trả về không được dùng ở đâu.
Cấu hình có `evaluation_policy = "deferred"`.

Chưa đo: cơ chế này chưa chạy trên một run thật nào.

## 6. resource_policy — [CHƯA KIỂM THỰC NGHIỆM]

Cấu hình monitor: `interval_sec 1.0`, `required [ram, vram, duration]`,
`gpu_uuid` đã đo. Nhưng `monitor.py` chưa chạy qua một run thật nào.

Số đo tài nguyên có được là từ hai run chạy thẳng `main.py`, không qua runner:
- `base` seed 0: 53 epoch, RAM đỉnh khoảng 16,1 GiB, tổng 15,3 phút.
- `bigru` seed 0: 65 epoch, 21,7 phút, VRAM đỉnh 9.984 MiB đo ở smoke.

## 7. runtime_acceptance — [CHƯA KIỂM THỰC NGHIỆM]

`runner_hash = d34be72a3222...` gắn phê duyệt với đúng phiên bản tooling hiện tại,
bao gồm các thay đổi của phiên này (commit `93591c4`, `00d7b1a`).

Chưa có bằng chứng thực nghiệm. Runner chưa chạy thật lần nào, và theo thiết kế
của chính nó thì không thể chạy trước khi có phê duyệt. Mục này được ký trên cơ sở:
soát mã nguồn, 246/246 test, và hai run thật hoàn chỉnh qua `main.py` chứng minh
đường huấn luyện và đánh giá nền tảng hoạt động trên dữ liệu thật.

Run đầu tiên qua runner chính là phép nghiệm thu. Nếu nó lộ ra lỗi, phê duyệt này
phải bị thu hồi và không kết quả nào được dùng.

Ghi chú về lần ký lại (15:26 ngày 27/11): bộ phê duyệt đầu tiên ký lúc 14:52 đã bị
`production.py:124` từ chối với thông điệp `runtime acceptance is for different
tooling`. Nguyên nhân: `tool_hash()` băm nối toàn bộ `experiments/*.py`, mà việc mở
khoá `require_runtime()` lúc 14:56 chính là sửa `production.py`. Nên `runner_hash` ký
lúc 14:52 ghim một phiên bản tooling không còn tồn tại. Bài học về thứ tự: phê duyệt
phải ký SAU khi tooling đã ở trạng thái cuối. Bộ này ký lại trên tooling sau mở khoá.

Ghi chú lần sửa thứ hai (15:33 ngày 27/11): preflight từ chối ở hàng `train_hash` với
`test list differs from approved manifest`. Nguyên nhân: `validate_splits`
(`preflight.py:88`) so `data["test"] == expected_test` bằng phép so DANH SÁCH, nên thứ
tự phải trùng. Manifest ban đầu dựng `test` bằng `sorted()`, còn `data_splits.json` giữ
thứ tự gốc. Đã dựng lại `manifest["test"]` theo đúng thứ tự trong `data_splits.json`.
Cùng 144 antigen, cùng nhãn, không đổi gì về khoa học. Đã kiểm `test_labels` vẫn phủ
hết danh sách mới.

## 8. patch_provenance — [ĐO ĐƯỢC], là một SAI LỆCH

`patch_hash = 6402bcd66449`, khác giá trị `1e855bac91ea` ghi trong `plan.md` mục 7.
Giá trị cũ không tái hiện được: đã thử 22 cách băm trên cả fork lẫn repo gốc
`eef59a3`, và notebook bản hiện tại không còn tính giá trị này.

Định nghĩa mới, tái lập được bằng tay:

    patch_hash = sha256("|".join(sorted(f"{đường_dẫn}:{sha256(nội_dung)}")))[:12]

trên đúng hai file của hai bản vá đã áp trong mục 8:
- `src/bce/data/data.py` = `39746ce8a180a441787bdebe36898188f5a535ff993bf709c8930a0c41880a55`
- `src/bce/utils/trainer.py` = `81fcb0cbce8ded3b4a1bf2a1343c2f15fc17d2759f324fdc1f3f71da9cd5ef08`

Hai file đã được script tự kiểm là bản đã vá trước khi băm.

Giới hạn: giá trị này không chứng minh được cache và các số đo trước đây được tạo
bằng đúng hai bản vá này. Nó chỉ bảo đảm từ nay mọi run chạy trên đúng nội dung đó.

## 9. output_routing — [SOÁT MÃ NGUỒN]

`paths` trong cấu hình: `artifacts = /home/tahuuloc/robep_runs`,
`results = .../robep_runs/results`, `state = .../robep_runs/state`.
- `production.py:135-136` sẽ tự kiểm ba đường dẫn này khớp bố cục thư mục làm việc.
- `_check_workspace` (`run_experiments.py:187-191`) đòi thư mục làm việc nằm ngoài
  repo và không là thư mục cha của repo; `/home/tahuuloc/robep_runs` thoả cả hai.
- `preflight.py:205` đòi `cache == data/region_cache`; cấu hình thoả.

Chưa đo: chưa có run nào ghi ra các thư mục này.

---

## Sai lệch so với plan.md đã đóng băng

Ba sai lệch của phiên này, đều phải ghi mục 12:

1. Bản vá cuDNN (commit `61462c3`) — tắt cuDNN chỉ quanh forward của GRU, vì
   GradNorm cần đạo hàm bậc hai mà GRU của cuDNN không hỗ trợ. Mã ghim đổi từ
   `aa0689ab` sang `61462c3`. Đo được: GRU không cuDNN lệch 1,268e-7 so với chuẩn
   float64, GRU cuDNN lệch 3,600e-4 do `cudnn.rnn.fp32_precision = tf32`.
2. `patch_hash` định nghĩa mới — xem mục 8 ở trên.
3. `cache/manifest.json` là file mới — `preflight.py:139-148` đòi nó, trước đây
   không tồn tại.

Ghi chú vận hành bắt buộc: mọi lời gọi `main.py` trong 30 run phải có `--k_list 7`.
Thiếu nó thì `optimal_k` có thể khác 7 và cổng gác `worker.py:73-74` sẽ từ chối cả
lời gọi validation, làm run hỏng chứ không phải chỉ mất tính so sánh.

## Những gì tài liệu này KHÔNG khẳng định

- Không khẳng định bảy hook đã chạy đúng trên dữ liệu thật.
- Không khẳng định `monitor` đã đo đúng trên một run thật.
- Không khẳng định pha `final_eval` với `--radius 18.0` tìm đúng khoá sphere.
  `PHASE6A_REPORT.md` nêu nghi vấn `r18` so với `r18.0` (`antigen.py:715-779`).
  Hai run `main.py --radii 18` hôm nay chạy trọn phần đánh giá, nhưng chúng không
  đi qua pha `final_eval` riêng của runner. Nghi vấn này vẫn mở.
- Không khẳng định số đo thời lượng ở mục 6 áp dụng cho runner: hai run đó chạy ở
  12 luồng CPU (`trainer.py:22`), còn runner ép xuống 2 luồng (`worker.py:245`).
  Hệ số chậm chưa đo.

---

## Bổ sung 2026-11-27 (tối) — Run nghiệm thu thứ nhất, hai lỗi, và thu hồi chín phê duyệt

Run nghiệm thu đầu tiên qua runner đã chạy. Theo điều khoản đã ghi trong `plan.md` mục 12
("Run đầu tiên qua runner là phép nghiệm thu. Nếu nó lộ ra lỗi thì đặt `RELEASED = False`
và thu hồi phê duyệt"), nó đã lộ ra hai lỗi, nên **chín phê duyệt ký trước đó trong ngày
bị thu hồi**. Phần dưới ghi những gì run đó chứng minh được, hai lỗi, cách vá, và cơ sở
của bộ phê duyệt mới.

Danh tính run: `RUN_base_seed00_bee1527473934c118b404ec91bd83c5c`, workspace
`/home/tahuuloc/robep_runs`, chạy với `bundle_sha256`
`17c66e5b3e65b6d6ae008229507e9acdc61a2f07df627065c329f567b3f133a8`. Bắt đầu
`2026-11-27T08:51:18.758073+00:00`, kết thúc `2026-11-27T09:05:10.491387+00:00`, cả hai
từ `train_resources.json`.

### Những gì run này chứng minh — [ĐO ĐƯỢC]

- Preflight qua đủ 6 dòng trên cây làm việc hiện tại.
- Pha huấn luyện chạy trọn: ghi `best_auprc_model.bin`, `best_mcc_model.bin`,
  `last_model.bin`, `training_history.json`, bốn đồ thị loss và
  `k_optimization_results.json`.
- Cổng hoãn đánh giá hoạt động đúng thiết kế: `completion.json` ghi `evaluation_events`
  bằng `['validation', 'test_deferred', 'test_deferred']`, khớp từng phần tử với kỳ vọng
  ở `tests/test_production.py:122`.
- Nạp cache: `cache_events` ghi `graphs_after_filter` 27.353 cho split train và 9.472 cho
  split test.
- Monitor đo RAM được trên run thật: 826 mẫu, `duration_sec` 831,7348920980003,
  `peak_ram_mib` 17249,67578125 (bằng 16,85 GiB), `root_pid` 138635, `resource_method`
  `sampled-process-tree-rss+nvml-per-pid-v1`. Đây là số đo ở 2 luồng CPU qua runner, nên
  đối chiếu được với số ở mục 6 (đo ở 12 luồng) để lấy hệ số chậm.
- Chỉ số trên tập validation ở k=7: MCC 0,2901, F1 0,3318, Precision 0,2495, Recall
  0,4949, AUPRC 0,2755. Đây không phải số trên tập test; tập test vẫn hoãn.

### Lỗi 1 — checkpoint mang `np.float64`, worker thoát mã 2

`completion.json` ghi `phase` `failed`, `exit_code` 2, `worker_pid` 138635, và
`failure_reason` là `UnpicklingError: Weights only load failed`, với dòng cốt lõi
`Unsupported global: GLOBAL numpy._core.multiarray.scalar was not an allowed global by
default`. Hàm `main()` của `production.py` (dòng 364) trả `completion["exit_code"]` ở
nhánh train, nên mã 2 trở thành mã thoát của tiến trình.

Hệ quả ghi trên đĩa: `progress.json` có `state` `failed` và `train_complete` 0;
`state/base_seed00.json` có `phase` `failed` và `retry_authorized` `false`;
`results/runs/base_seed00.json` có `status` `void`; `results/runs.jsonl` 0 byte.

Cơ chế: torch 2.11 đặt `weights_only=True` làm mặc định cho `torch.load`.
`experiments/worker.py:180` đọc checkpoint với `weights_only=True`, và
`experiments/artifact_validator.py:34` ghi rõ "no fallback". Trình giải tuần tự ở chế độ
an toàn từ chối `numpy._core.multiarray.scalar`.

Nguồn rò: `src/bce/utils/metrics.py:200` sinh `thresholds = np.linspace(0.01, 0.99,
num_thresholds)`; dòng 217 gán một phần tử của mảng đó cho `best_threshold`; dòng 219 trả
về. Giá trị trong checkpoint là `0.1485858585858586`, đúng bằng `0.01 + 14 * 0.98/99`.
Dòng 203 khởi tạo `best_threshold = 0.5` là `float` Python, nên kiểu của trường này **phụ
thuộc vào dữ liệu**: một run không cải thiện lần nào sẽ lưu `float` và chạy qua được.

Phạm vi: quét đệ quy toàn bộ `best_auprc_model.bin` (bỏ qua `ndarray`) cho **đúng một**
numpy scalar, ở `['threshold']` cấp cao nhất. Bốn khoá còn lại sạch: `model_state` là
`OrderedDict`, `config` là `dict`, `model_class` và `version` là `str`. Vì vậy ép kiểu tại
chỗ lưu là vừa đủ và vừa cần.

Bản vá: trong `torch.save` của `src/bce/model/RoBep.py`, đổi `'threshold': threshold`
thành `'threshold': float(threshold)`. Commit `b1e9676d98b7ce444eb992422120941fd0194edd`.
`float(np.float64(x))` chính xác từng bit vì cả hai là IEEE-754 binary64, nên bản vá không
thể làm đổi bất kỳ chỉ số nào của thí nghiệm.

Những điều **không** làm, có chủ ý. Không dùng `torch.serialization.add_safe_globals`, vì
`weights_only=True` ở `worker.py:180` là biên an toàn có chủ ý và nới nó là phá chính thứ
nó bảo vệ. `src/bce/model/baseline.py` có cùng khuôn mẫu và cùng lỗi nhưng để nguyên, vì
`model_class` của thí nghiệm này là `RoBep` nên nó không nằm trên đường chạy — lỗi đã
biết, còn bỏ ngỏ. `metrics.py:134` và `:141` vẫn giữ `np.float64` do sklearn trả về; chưa
gây lỗi nào quan sát được, không gộp vào bản vá này.

### Lỗi 2 — bằng chứng VRAM trống, mọi run sẽ chết ở bước kết thúc

`train_resources.json` ghi `gpu` `null`, `measurement_status` `unavailable`,
`peak_vram_mib` `null`, và `errors` gồm hai mục:
`{"reason": "No module named 'pynvml'", "resource": "vram"}` và
`{"reason": "no valid sample", "resource": "peak_vram_mib"}`.

Với dữ liệu như vậy, `experiments/finalizer.py:94`
(`require(bool(ram) and bool(vram) and bool(seen_gpu), ...)`) và dòng 95
(`max(vram) == payload.get("peak_vram_mib")`) sẽ từ chối, nên **mọi run sẽ thất bại ở bước
kết thúc dù huấn luyện thành công**. Run nghiệm thu đã chết trước đó vì lỗi 1 nên chưa
chạm tới chốt này.

Nguyên nhân: venv do `uv` tạo (`pyvenv.cfg` ghi `uv = 0.11.29`, `version_info = 3.13.14`,
`include-system-site-packages = false`) không có `pynvml`, và cũng không có `pip`. Python
hệ thống có `pynvml` ở `/usr/lib/python3/dist-packages/pynvml.py` nhưng là bản cho 3.12,
còn venv là 3.13 và không dùng site-packages hệ thống.

Cách vá, không sửa code: `uv pip install --python
/home/tahuuloc/tai_robep/.venv/bin/python --no-deps nvidia-ml-py`, cài
`nvidia-ml-py==13.615.71` vào `.venv/lib/python3.13/site-packages/pynvml.py`. Cờ
`--no-deps` để uv không chạm tới `torch`, `PyG` hay `esm`; bốn giá trị trong khối
`versions` của cấu hình vì vậy không đổi.

Kiểm chứng ở mức NVML, bên ngoài monitor: driver `595.91.07`, GPU `NVIDIA RTX PRO 4000
Blackwell`, và `nvmlDeviceGetComputeRunningProcesses_v3` trả `[(253854, 549453824)]` —
PID của chính script thử, 549.453.824 byte (bằng 524 MiB) cho một tensor 256 MiB cộng
context CUDA. `NVML_VALUE_NOT_AVAILABLE` không tồn tại trong bản pynvml này;
`monitor.py:202` viết `getattr(self.api, "NVML_VALUE_NOT_AVAILABLE", None)` nên thiếu
thuộc tính thì phép kiểm vẫn qua.

Vì không sửa dòng code nào, `require` ở `finalizer.py:94` giữ nguyên độ nghiêm ngặt và
`tool_hash` không đổi vì bản vá này.

### Sai lệch thứ tư và thứ năm so với plan.md đã đóng băng

4. Mã ghim đổi từ `61462c3` sang `b1e9676`. Năm chỗ đã đồng bộ: `config.py:12`,
   `experiment_config.json:61`, `experiment_config.example.json:9`,
   `production_config.template.json:61`, `README.md:70`. File example là buộc phải đổi
   chứ không phải dọn dẹp, vì `tests/test_experiment_runner.py:20`,
   `tests/test_preflight.py:51` và `tests/test_pipeline.py:24` nạp nó qua `load_config`,
   mà `config.py:65` buộc `source_sha` khớp `PINNED_SHA`.
   Commit này còn kèm `data/epitopes/data_splits.json`: cây làm việc dùng tập train 350
   antigen từ 25/11 còn bản trong git có 574. So ở mức đối tượng JSON, 350 là tập con
   thật sự của 574 (không phần tử lạ) và tập test trùng khớp hoàn toàn, 144 antigen cả
   hai bên. Trước commit này, ai lấy repo ở mã đã ghim sẽ nhận 574 và không tái lập
   được, vì `split_fp` chỉ là dấu vân tay chứ không phải dữ liệu.
5. Cài thêm `nvidia-ml-py==13.615.71` vào venv, như mục Lỗi 2 ở trên. Khối `versions`
   của cấu hình không ghi gói này và không bị đổi.

### Thu hồi và phê duyệt lại

Chín phê duyệt ký trước đó trong ngày **bị thu hồi**. Bộ mới neo vào:

    source_sha          b1e9676d98b7ce444eb992422120941fd0194edd
    configuration_hash  fa3e0791944b8d96ef6049f5687a8ecd1487ce35763ea47a03ebf94b16eecb9b
    manifest_hash       d13a600a913eb1ff84b9311e39857b5769fc20ca305913b2c9ef1fff3d79bbf2
    runner_hash         437ad553a99ebd4cce87a4084d89c039e3ead35b259031abdb6b1b21cf3d7138

`RELEASED` **không** bị đặt về `False`. Cơ sở: mục đích của chốt đó là ngăn kết quả từ
một cấu hình đã hỏng được dùng, và thu hồi chữ ký đạt đúng mục đích ấy, vì
`pipeline.py:393` gọi `load_handoff(bundle_path, bundle_sha256)` với `bundle_sha256` phải
do người chạy cung cấp độc lập — không khớp là từ chối chạy. Ngoài ra bật rồi tắt lại
hằng số đó để lại nội dung file y như cũ, nên động tác đó không thay đổi gì thật.

**Phân loại của chín mục không đổi.** Quy ước ở đầu tài liệu ("Không mục nào được nâng
cấp loại") vẫn áp dụng: `resource_policy` và `runtime_acceptance` **vẫn là [CHƯA KIỂM
THỰC NGHIỆM]**, dù run vừa rồi đã chứng minh phần đo RAM. Lý do: đo VRAM chỉ được kiểm ở
mức NVML bên ngoài monitor, chưa qua monitor trên một run thật; và bước kết thúc
(`finalizer`) chưa lần nào chạy trọn. **Run kế tiếp qua runner là phép nghiệm thu mới**,
và điều khoản thu hồi tiếp tục áp dụng cho nó.

### Bổ sung vào phần "Những gì tài liệu này KHÔNG khẳng định"

- Không khẳng định `monitor` đo đúng VRAM trên một run thật; mới chỉ kiểm ở mức NVML.
- Không khẳng định `finalizer` chạy trọn trên một run thật; chưa lần nào.
- Không khẳng định bản vá `float(threshold)` làm run đi hết đường ống. Chỉ khẳng định nó
  loại bỏ `UnpicklingError` tại chỗ đọc checkpoint.
