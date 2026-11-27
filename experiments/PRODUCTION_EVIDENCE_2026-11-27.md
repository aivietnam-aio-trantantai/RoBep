# Bằng chứng cho 9 phê duyệt sản xuất — 2026-11-27

Máy: `24gb` (tahuuloc@100.96.254.4), GPU NVIDIA RTX PRO 4000 Blackwell,
UUID `GPU-fc51d327-4769-4e85-bcbc-32613c8f914f`.

| Đại lượng | Giá trị |
|---|---|
| `source_sha` | `61462c30adeadba2a637b7029f33fb62942f70c8` |
| `configuration_hash` | `3e681e1e73889ad5b9b943b00d31f99b9325f4bd20635a3fc00713cf91d5ac27` |
| `manifest_hash` | `4886678cef6c1ef6c4eebb7c2280adac2898475a794e024dce44922e157c5ffe` |
| `runner_hash` | `7abf960da9fa0ca950e85d31ec102890694651e3e57037b22c4f8d76e41f65ee` |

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

`runner_hash = 7abf960da9fa...` gắn phê duyệt với đúng phiên bản tooling hiện tại,
bao gồm các thay đổi của phiên này (commit `93591c4`, `00d7b1a`).

Chưa có bằng chứng thực nghiệm. Runner chưa chạy thật lần nào, và theo thiết kế
của chính nó thì không thể chạy trước khi có phê duyệt. Mục này được ký trên cơ sở:
soát mã nguồn, 246/246 test, và hai run thật hoàn chỉnh qua `main.py` chứng minh
đường huấn luyện và đánh giá nền tảng hoạt động trên dữ liệu thật.

Run đầu tiên qua runner chính là phép nghiệm thu. Nếu nó lộ ra lỗi, phê duyệt này
phải bị thu hồi và không kết quả nào được dùng.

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
