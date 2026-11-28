# plan.md — RoBep gốc vs RoBep + RegionBiGRU

**Trạng thái: FROZEN ngày 2026-11-21.** Các mục 1-9 và 11 đã chốt trước
khi có bất kỳ kết quả so sánh nào, và KHÔNG được sửa. Mọi phát hiện hay
thay đổi về sau ghi vào mục 12, kèm ngày và lý do; phân tích phát sinh
thêm phải đánh dấu EXPLORATORY.

Mục 10 không phải quyết định mà là danh sách kiểm tra phải hoàn thành
TRƯỚC khi chạy run thật. Chưa tick đủ 3 mục thì chưa được bắt đầu.

Ngày tạo: 2026-11-16
Ngày freeze: 2026-11-21
Người chịu trách nhiệm: Trần Tấn Tài

---

## 1. Câu hỏi nghiên cứu

Nhánh RegionBiGRU (theo sơ đồ kiến trúc v2) có làm tăng AUPRC trên tập
test của RoBep hay không?

## 2. Giả thuyết

H1: RoBep + RegionBiGRU có AUPRC trên test cao hơn RoBep gốc.

## 3. Metric

**Metric CHÍNH — chỉ một, dùng để kết luận:**
AUPRC theo residue, lấy từ `evaluate_model` ở chế độ eval. Đây là AUPRC
sau khi đã gộp top-k region và lấy trung bình xác suất cho mỗi residue —
cùng định nghĩa với con số 0.2649 trong kết quả tham chiếu.

Lý do chọn AUPRC:
- Không cần ngưỡng, nên miễn nhiễm với lỗi ở mục 8.
- Tỉ lệ epitope chỉ 7.1% (2.594/36.740). Với dữ liệu lệch như vậy AUPRC
  phản ánh đúng hơn AUROC.

Lý do chỉ một metric: nhìn 12 metric thì xác suất có ít nhất một kết luận
nhầm là 1 − 0.95^12 = 46%. Nhìn một metric là 5%.

**Metric PHỤ — báo cáo đầy đủ, KHÔNG dùng để kết luận:**
- AUROC, AUROC0-1 — không cần ngưỡng, sạch.
- Các metric nhị phân ở chế độ **VOTING** — dùng ngưỡng lưu trong
  checkpoint, ngưỡng đó đến từ val, nên sạch.

**KHÔNG dùng để kết luận:** các metric nhị phân ở chế độ PROBABILITY
(Accuracy, Precision, Recall, F1, AgIoU, MCC). Lý do ở mục 8. Nếu in ra
thì phải kèm đúng dòng ghi chú đó.

## 4. Decision rule — viết trước khi có bất kỳ kết quả nào

Với mỗi seed i, tính hiệu ghép cặp:

    d_i = AUPRC_bigru(seed i) − AUPRC_baseline(seed i)

Báo cáo trung bình của d và khoảng tin cậy t 95%.

- Khoảng tin cậy nằm hẳn **trên 0**  → ủng hộ H1
- Khoảng tin cậy nằm hẳn **dưới 0**  → bác bỏ H1
- Khoảng tin cậy **chứa 0**          → inconclusive

**Bắt buộc báo cáo kèm:** khoảng tin cậy bootstrap lấy mẫu lại **cả seed
lẫn protein** (144 protein, 2000 lần lặp). Khoảng này KHÔNG nằm trong
decision rule, nhưng phải có trong báo cáo, vì khoảng theo seed chỉ phản
ánh nhiễu do seed, không phản ánh nhiễu do tập test nhỏ.

**Quy tắc chống thêm seed:** N cố định trước. Nếu kết quả inconclusive thì
báo cáo inconclusive. KHÔNG chạy thêm seed để mong khoảng tin cậy vượt
ngưỡng — đó là optional stopping.

## 5. Kill criterion

Dừng hướng RegionBiGRU nếu khoảng tin cậy nằm hẳn dưới 0, hoặc nếu
inconclusive với trung bình d < +0.002 AUPRC (hiệu ứng quá nhỏ so với
ngân sách hiện có để đo được).

## 6. Seed và ngân sách

    Số seed mỗi nhánh N = 15
    Danh sách seed      = 0, 1, 2, ..., 14   (giống hệt nhau ở cả hai nhánh)
    Tổng số run         = 30

Ngân sách Kaggle: 30 giờ GPU mỗi tuần, 12 giờ mỗi session, đĩa tối đa
57.6 GiB, RAM 30 GiB, 2× Tesla T4 (14.6 GiB mỗi cái).

Máy local không dùng được: 31.5 GB RAM (ngang Kaggle) và GPU RTX 500 Ada
Laptop chỉ 4 GB VRAM (T4 có 14.6 GB).

RAM là ràng buộc chặn: `SphereGraphDataset` giữ toàn bộ đồ thị trong RAM
(`data.py:868-870`, `get()` trả `self.data_list[idx]`), không có đường
đọc lười. Đo được: tập test 144 protein ở bán kính 18 cho cache 3.68 GB;
tập train 574 protein ghi được 14.1 GB thì OOM ở mốc RAM 30.9 GiB. Thêm
nữa `create_data_loader` dựng cả train lẫn test cùng lúc (`data.py:1368-1377`).
Đó là lý do của hai sai lệch ở mục 7.

Đo được từ lần chạy đo ngày 2026-11-21 (`measure_r18.log`, seed 0,
N_TRAIN=250, radii=[18], 2 epoch, Tesla T4):

    Khởi động                       :  0.8 phút
    Dựng cache (train + test)       : 32.0 phút   (Data loading time: 1921.14 s)
    Mỗi epoch (train + validation)  :  0.7 phút   (đo 2 lần, giống nhau)
    Tối ưu k (1 giá trị, sau vá 3)  :  0.7 phút
    2 lần eval trên test            :  3.1 phút
    Tổng                            : 38.3 phút   (mã thoát 0)
    RAM đỉnh                        : 21.8 GiB / 30 GiB
    VRAM đỉnh                       : 11886 MiB / 15360 MiB  (chỉ tiến trình con)
    Kích thước cache                :  9.58 GiB  (train 5.90 + test 3.67)

Lần chạy đo thứ hai (2026-11-21, NẠP cache thay vì dựng) — ĐÂY là bộ số
dùng để lập ngân sách, vì mọi run thật đều nạp cache (xem mục 7):

    Chép cache từ Kaggle Dataset    :  1.2 phút  (9.58 GiB trong 74 s)
    Nạp cache vào RAM               :  3.6 phút  (Data loading time: 218.91 s)
    Mỗi epoch (train + validation)  :  0.45 phút
    Tối ưu k                        :  0.7 phút
    2 lần eval trên test            :  3.9 phút
    Tổng run 2 epoch                :  9.8 phút  (mã thoát 0)
    RAM đỉnh                        : 15.4 GiB / 30 GiB
    VRAM đỉnh                       : 10596 MiB / 15360 MiB
    Train / Val / Test samples      : 7.658 / 4.019 / 9.472
    Số đồ thị trong cache           : train 28.700, test 17.759

Ước tính một run đầy đủ 120 epoch khi đã có cache:
    3.6 + 120 × 0.45 + 0.7 + 3.9 = **62 phút**

Setup (clone, vá, cài gói, chép cache) 6.4 phút, tính một lần mỗi session.

Early stopping `patience=15` có thể dừng trước 120 epoch, nên đây là cận trên.

Ngân sách tổng với N=15, chạy song song 2 GPU:
    15 cặp × ~62 phút ≈ 15.5 giờ, trong hạn mức 30 giờ/tuần.
    Giới hạn session 12 giờ cho phép ~11 cặp, nên cần 2 session.
    Còn dư ~14.5 giờ cho hỏng hóc, chạy lại, và nhánh BiGRU chậm hơn.

Cache đã lưu thành Kaggle Dataset `robep-cache-r18-250`, kèm `env.json`
chứa commit, patch_hash, train_hash. Mọi run sau gắn dataset này và bỏ
qua 32 phút dựng cache.

Hai GPU cho phép chạy song song baseline trên device 0 và RegionBiGRU
trên device 1. Kaggle tính hạn mức theo thời gian session chứ không
theo từng GPU, nên 2N run chỉ tốn N lần thời gian. Với N=10:
10 cặp × ~1.6 giờ ≈ 16 giờ, vừa trong 30 giờ/tuần.

## 7. Cấu hình — giống hệt nhau ở cả hai nhánh

Repo: https://github.com/YitaoXU/robep.git, commit `eef59a3`

Lệnh chạy:

    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python main.py --mode train --val --k_list 7 --radii 18 \
        --seed <i> --device_id <0 hoặc 1>

Hai SAI LỆCH có chủ đích so với công thức gốc, do giới hạn 30 GiB RAM.
Cả hai áp dụng y hệt cho cả hai nhánh, nên so sánh giữa baseline và
RegionBiGRU vẫn hợp lệ; chỉ mất tính so sánh với số công bố của bài báo.

  S1. `--radii 18` thay vì [16, 18, 20].
  S2. Tập train cắt từ 574 xuống 250 protein. Tập test giữ nguyên 144,
      không đụng tới, nên không tạo rò rỉ dữ liệu. Tập con lấy bằng
      `sorted()` rồi `random.Random(12345).shuffle()` nên xác định; mọi
      run phải in ra cùng một `sha256` của danh sách train.
      sha256 danh sách train = 82a241897ca0
      sha256 các bản vá (patch_hash) = 1e855bac91ea

`PYTHONHASHSEED=0` là bắt buộc: `data.py:1253-1264` shuffle một `set`,
nên không cố định hash seed thì cùng seed vẫn cho tập val khác nhau
giữa các tiến trình.

Mặc định giữ nguyên theo `main.py` (đã đối chiếu: trùng khớp hoàn toàn
với `config.json` của checkpoint tác giả, hơn 40 tham số, không lệch
tham số nào):
num_epoch 120, batch_size 64, lr 5e-05, weight_decay 1e-05, patience 15,
threshold 0.5, mixed_precision false, radii [16,18,20], zero_ratio 0.3,
undersample 0.5, scheduler cosine_restart, gradnorm true.

Eval: `--radius 18.0 --k 7 --split test`, dùng
`best_auprc_model.bin` (xem mục 9).

**S3 — BẮT BUỘC NẠP CACHE, KHÔNG BAO GIỜ ĐỂ RUN TỰ DỰNG.**
`SphereGraphDataset.__init__` (`data.py:489-497`) đi một trong hai đường:
có file cache thì `_load_cache()`, không có thì `_build_dataset()`. Nhưng
`zero_ratio` và `undersample` CHỈ được áp dụng trong `_load_cache_hdf5`
(`data.py:795-859`), không áp dụng lúc dựng. Đo được, cùng seed 0 cùng
250 protein: lần dựng cho Val samples 6.304 và 175 batch train mỗi epoch;
lần nạp cho 4.019 và 120 batch. Tỉ lệ 4019/6304 = 0.638, khớp với
`zero_ratio=0.3`.

Nghĩa là một run tự dựng cache train trên tập dữ liệu KHÁC với một run
nạp cache, và không báo lỗi gì. Mọi run phải gắn Kaggle Dataset
`robep-cache-r18-250` và chép cache vào trước khi chạy. Ô setup kiểm
`env.json["train_hash"]` của dataset khớp với `train_hash` hiện tại, và
dừng hẳn nếu lệch.

**Số luồng CPU thực tế là 2, không phải 4.** Dù đặt `OMP_NUM_THREADS=4`,
`torch.get_num_threads()` báo 2. Không ảnh hưởng tính công bằng vì cả hai
nhánh đều như vậy, nhưng mỗi run phải in ra con số này và nó phải là 2.

**Môi trường phải ghi lại cho mỗi run:** tên GPU, số CPU thread
(`torch.set_num_threads()` đặt cố định và giống nhau ở hai nhánh), phiên
bản torch / torch_geometric / esm, git commit, và liệu run đó có chạy
song song với một run khác hay không.

**Quy tắc song song:** hai GPU cho phép chạy baseline trên device 0 và
BiGRU trên device 1 cùng lúc. Nếu làm vậy thì **luôn chạy theo cặp cùng
seed cùng lúc**, không bao giờ để một nhánh chạy một mình còn nhánh kia
chạy chung với tiến trình khác — tranh chấp CPU làm đổi điều kiện.

## 8. Các bản vá — áp dụng y hệt cho cả hai nhánh

| # | File:dòng | Sửa gì | Lý do |
|---|---|---|---|
| 1 | `src/bce/utils/loading.py:20` | `csv_name: str = "epitopes.csv"` → `None` | Mặc định cũ khiến nhánh `if csv_name is None` không bao giờ chạy. Không sửa thì không chạy được. |
| 2 | `data_preparation.py:21` | `esm_token=` → `token=`; `override=True` → `False` | Sửa tên tham số cho khớp chữ ký hàm. Không dùng trong luồng train. |
| 3 | `src/bce/utils/trainer.py:803` | `k_values = [1,...,14]` → `k_values = list(self.args.k_list)` | Xem bên dưới. |
| 4 | `src/bce/data/data.py:744` | `np.zeros((data.num_nodes, 1280))` → `np.zeros((data.num_nodes, 1))` | Xem bên dưới. |

Chi tiết bản vá 4:

    # truoc
    all_embeddings2.append(np.zeros((data.num_nodes, 1280), dtype=np.float32))
    # sau
    all_embeddings2.append(np.zeros((data.num_nodes, 1), dtype=np.float32))

Dữ liệu không có thư mục `data/embeddings/esm2/`, nên `data.py:527` luôn
thấy file ESM2 không tồn tại và nhánh này chạy cho MỌI region, cấp phát
một mảng toàn số 0 mới mỗi lần rồi tích luỹ trong `all_embeddings2` —
đúng nơi tiến trình bị OOM. `embeddings2` chỉ được đọc ở
`src/bce/model/baseline.py:172` trong lớp `EP` khi `encoder == 'esm2'`;
mô hình ở đây là `RoBep` với `encoder: esmc`, nên trường này không được
dùng. Giữ nguyên hình dạng hai chiều, chỉ thu từ 1280 cột xuống 1 cột,
để đoạn ghi và đoạn đọc HDF5 vẫn khớp nhau.

Chi tiết bản vá 3:

    # truoc
    k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    # sau
    k_values = list(self.args.k_list)

Lý do: cờ `--k_list` được khai báo ở `main.py:45` nhưng không dòng nào
trong repo đọc nó. Danh sách thật gõ cứng là [1..14], trong khi cả banner
(`main.py:166`) lẫn thông báo (`trainer.py:786`) đều ghi sai là [1..7].
Nếu không vá, `k` sẽ được chọn riêng cho từng run bằng cách tối đa voted
MCC trên val — baseline có thể ra k=9, BiGRU ra k=5, và khi đó không còn
so sánh được "có BiGRU hay không". Vá xong, chạy với `--k_list 7` để cố
định k=7 đúng thiết kế trong bài báo và sơ đồ v2.

Toàn bộ bản vá phải nằm trên một nhánh git riêng, có commit hash ghi vào
mỗi dòng của `runs.jsonl`.

## 9. Chọn checkpoint

Dùng `best_auprc_model.bin` (`trainer.py:150, 281`), lưu khi
`val_metrics['node_auprc']` tăng, tính trên val.

KHÔNG dùng `best_mcc_model.bin`. Lý do: `graph_mcc` (`trainer.py:273`) là
MCC ở mức *vùng*, nhãn thật là `recall_region > 0.5` tức "hình cầu này có
chứa quá nửa số epitope của protein hay không" (`antigen.py:659`). Nó đo
chất lượng nhánh dự đoán vùng, không đo chất lượng dự đoán epitope theo
residue.

## 10. Phải kiểm chứng TRƯỚC khi chạy thật

- [x] **Tập val có tái lập được không — PHẦN CƠ CHẾ, xong 2026-11-21.**
      `data.py:1243` tạo một `set` của chuỗi, `data.py:1254`
      `list(protein_keys)` đọc nó ra, `data.py:1260-1261` mới
      `random.seed(seed)` rồi `random.shuffle`. Seed chỉ cố định phép
      hoán vị, không cố định danh sách bị hoán vị; thứ tự lặp của `set`
      chuỗi phụ thuộc hàm băm mà CPython gieo lại mỗi tiến trình.
      ĐO ĐƯỢC (`test_hashseed.py`, bản sao y nguyên logic đó chạy trên
      250 khoá giả, 5 tiến trình mỗi trường hợp):
      không đặt `PYTHONHASHSEED` → **5/5 tập val khác nhau** ở cùng
      `seed=0` (hash 46e817bf72c9, 06fadb58872b, b260f2c5a506,
      79eed980a8ec, 53c28c2e5ddc); đặt `PYTHONHASHSEED=0` → **5/5 giống
      nhau** (hash 5ddf53c6efa9). Nên `PYTHONHASHSEED=0` ở mục 7 là
      điều kiện cần để thí nghiệm có nghĩa, không phải đề phòng.
      CÒN LẠI (làm trên Kaggle trước 30 run thật): gọi
      `create_data_loader(val=True, seed=0)` trong 2 tiến trình riêng
      với `PYTHONHASHSEED=0`, in danh sách protein val thật, so sánh.
      Phần đã đo ở trên là cơ chế trên khoá giả, chưa phải đầu-cuối trên
      dữ liệu thật.
- [x] **Thứ tự residue trong RegionBiGRU — xong 2026-11-21.**
      LƯU Ý: tiêu chí ghi trong mục này ban đầu ("đầu ra phải không
      đổi") là ngược. Xem mục 12, ngày 2026-11-21.
      ĐO ĐƯỢC (`test_region_gru.py`, 8/8 phép kiểm qua):
      đảo thứ tự nút mà giữ `covered_indices` tăng dần → đầu ra lệch
      **0.537** so với đầu ra cũ bị đảo theo, tức BiGRU đọc chuỗi thật.
      Đổi khoảng cách residue (gap 1 → 10) mà giữ nguyên đặc trưng nút
      → lệch **0.832**, tức `gap_enc` được dùng thật.
      `covered_indices` giảm dần → `AssertionError` đúng như thiết kế.
      Và quan trọng nhất: chạy từng vùng một theo đường dự phòng
      (`antigen.py:1027`, một `Data` đơn, `covered_indices` phẳng) cho
      kết quả khớp đường batch tới **5.96e-08**, đúng bằng nửa epsilon
      của float32 — hai đường cho cùng một số, lệch một bit cuối. Điều
      này đồng thời chứng minh `out[mask]` trả về đúng thứ tự nút ban
      đầu, chỗ trước đó chỉ là suy luận.
- [x] **Vùng chỉ có 1 residue — xong 2026-11-21.** `test_region_gru.py`
      phép kiểm 7 và 8: vùng 1 residue chạy riêng cho ra `(1, 8)` không
      lỗi; vùng 1 residue nằm cạnh vùng 4 residue trong cùng batch cho
      kết quả khớp với khi chạy riêng tới 5.96e-08, nên padding của vùng
      dài không rò rỉ sang vùng ngắn. Không có NaN.

## 11. Giới hạn đã biết — ghi vào báo cáo

1. **Số tham chiếu không dùng để so sánh.** Bảng kết quả
   `20250626_110438` (AUPRC 0.2649) đến từ checkpoint tác giả phát hành.
   `save_config` (`trainer.py:1061-1104`) không ghi lại cờ `--val`, và
   `main.py` có thể đã đổi mặc định trong 14 tháng giữa ngày train
   checkpoint (26/06/2025) và commit được dùng (18/08/2026). Vì vậy không
   xác định được checkpoint đó chọn mô hình trên split nào. Chỉ dùng tham
   chiếu, không dùng làm baseline.
2. **Ngưỡng bị tối ưu trên split đang chấm.** `metrics.py:200-217` quét
   `np.linspace(0.01, 0.99, 100)` tối ưu F1, và `results.py:153` gọi nó
   với `find_threshold=True` trên chính split đang đánh giá (mặc định
   test, `main.py:39`). Xác nhận độc lập: ngưỡng ghi trong file kết quả là
   `0.40595959595959596`, đúng bằng `np.linspace(0.01, 0.99, 100)[40]`,
   sai lệch 0.00e+00. Vì vậy mọi metric nhị phân ở chế độ PROBABILITY đều
   bị thổi lên.
3. **Metric chọn checkpoint lệch với metric báo cáo.** `node_auprc` lúc
   train đếm node theo từng region (một residue nằm trong nhiều region bị
   đếm nhiều lần, không gộp theo protein), còn AUPRC lúc báo cáo đã gộp
   top-k. Hai đại lượng tương quan nhưng không trùng.
4. **Confound số tham số — nặng hơn sơ đồ v2 ghi.** Sơ đồ ghi "≈330k,
   chủ yếu là BiGRU", nhưng đó chỉ là phần GRU. Đo thật bằng
   `check_dims.py` ngày 2026-11-21: baseline 4.758.039 tham số, nhánh
   BiGRU 5.725.239, chênh **967.200 = +20.3%**. Phân rã:
   GRU 326.784 + `gap_enc` 32 + `AttentionPooling` 106.688 +
   `global_predictor` 106.688 + `node_classifier` 426.752 +
   `LayerNorm` 256. Cộng lại đúng 967.200, không dư tham số nào.
   Nếu BiGRU thắng, chưa tách được "nhờ cơ chế BiGRU" với "nhờ model
   to hơn 20%". Nếu ngân sách cho phép, thêm nhánh đối chứng cùng số
   tham số (ví dụ nới `node_dims` của baseline cho bằng).
5. **Huấn luyện ở một bán kính và trên 250 protein** (sai lệch S1 và S2,
   mục 7). Số tuyệt đối sẽ thấp hơn bài báo và không dùng để so với kết
   quả công bố. So sánh giữa hai nhánh không bị ảnh hưởng vì cả hai dùng
   đúng cùng một tập dữ liệu và cùng cấu hình.
6. **Một bán kính dùng lớp Dataset khác với nhiều bán kính.**
   `create_datasets` trả về `SphereGraphDataset` khi `len(radii)==1` và
   `MultiRadiusGraphDataset` khi nhiều hơn (`data.py:1121-1139`). Vì sai
   lệch S1 cố định một bán kính, cả hai nhánh đều đi qua
   `SphereGraphDataset`, nên so sánh không bị ảnh hưởng. Nhưng số đo về
   thời gian và bộ nhớ ở mục 6 chỉ đúng cho đường chạy một bán kính.
7. **Cache region không mang danh sách train trong tên file.**
   `data.py` đặt tên `region_cache/sphere_r{radius}/train_dataset_complete.h5`,
   nên nếu danh sách train đổi mà cache cũ còn đó thì code nạp lại cache
   cũ, không báo gì. Ô setup chặn bằng một file dấu `.train_hash`: hash
   khác thì xoá cache. Phải giữ cơ chế này trong mọi lần chạy.
8. **Cache hỏng không báo lỗi.** `data.py:681-684` nuốt ngoại lệ khi đọc
   cache và trả về `data_list = []`. Train trên dataset rỗng vẫn chạy và
   vẫn in ra con số. Phải kiểm `len(dataset) > 0` trước mỗi lần train.
9. **Đường dựng cache và đường nạp cache cho hai tập dữ liệu khác nhau**
   (xem S3, mục 7). Kết quả trong báo cáo đến từ đường nạp cache, tức
   tập đã lọc theo `zero_ratio=0.3` và `undersample=0.5`. Các số đo thời
   gian của lần chạy đầu ngày 2026-11-21 (dựng cache) đã bị loại khỏi
   mục 6 vì lý do này.
10. **Tài liệu trong repo lệch với code ở ít nhất 5 chỗ** (`"Save best F1
   model"` nhưng lưu theo MCC; help `--val` ghi "combine train+val" nhưng
   lấy test làm val; banner và thông báo ghi k=[1..7] nhưng code duyệt
   [1..14]; type hint `-> pd.DataFrame` nhưng trả về tuple). Trong repo
   này chỉ tin code, không tin comment.

## 12. Ghi chú bổ sung sau khi freeze

(Không sửa bất cứ mục nào ở trên. Mọi phát hiện giữa chừng ghi vào đây,
kèm ngày, và phân tích thêm phải đánh dấu EXPLORATORY.)

- 2026-11-21: **Lát cắt val còn phụ thuộc PHIÊN BẢN PHỤ CỦA PYTHON, không
  chỉ `PYTHONHASHSEED`.** Phát hiện khi cùng một `test_hashseed.py`, cùng
  máy, cùng `seed=0`, cùng `PYTHONHASHSEED=0` lại cho hai hash khác nhau
  tuỳ môi trường conda. ĐO ĐƯỢC, `hash('1000_A')` với `PYTHONHASHSEED=0`:
  Python 3.10.22 (Windows, MSVC) → `-8441845281083349708`;
  Python 3.13.9 (Windows, MSVC) → `-7910106771320278984`;
  Python 3.13.18 (Linux, Clang) → `-7910106771320278984`.
  Hai bản 3.13 khác hệ điều hành và khác trình biên dịch cho CÙNG một số,
  bản 3.10 cho số khác. Nên phụ thuộc là ở phiên bản phụ của Python, không
  ở hệ điều hành. Lý do có lẽ là Python đổi thuật toán băm chuỗi mặc định
  từ 3.11; điều đó CHƯA ĐO, chỉ đo được rằng 3.10 khác 3.13.
  HỆ QUẢ: 30 run trải qua ít nhất hai phiên Kaggle cách nhau nhiều ngày.
  Kaggle nâng image giữa chừng thì lát cắt đổi và các run trước với sau
  không so sánh được, mà không có dòng log nào báo. Ba việc chặn, đưa vào
  ô setup ở bước fork: (a) ghim môi trường Kaggle về "pin to original
  environment" trong notebook settings; (b) ghi `sys.version` vào
  `env.json` — ô setup hiện ghi torch, torch_geometric, esm nhưng KHÔNG
  ghi Python, đó là lỗ hổng vì Python mới là thứ quyết định lát cắt;
  (c) tính hash danh sách protein val thật một lần trên Kaggle, ghi vào
  mục này, assert ở đầu mỗi run. Dấu vân tay (c) bắt được cả ba nguyên
  nhân cùng lúc: thiếu `PYTHONHASHSEED`, danh sách train đổi, Python đổi.
  ĐÍNH CHÍNH: ở một tin trước mình đã nói hai hash trùng nhau chứng minh
  lát cắt không phụ thuộc máy. Sai. Chúng trùng vì hai Python đó cùng
  phiên bản phụ.
- 2026-11-21: **Mục 8 ghi 4 bản vá, thực tế chỉ 2.** Bảng mục 8 do mình
  viết và nó sai. Bản vá 1 (`loading.py:20` `csv_name` mặc định) và bản
  vá 2 (`data_preparation.py:21` `esm_token=`/`override=True`) mô tả
  những thay đổi mà upstream VỐN ĐÃ đúng — kiểm lại trên repo ở commit
  `eef59a39`: `loading.py:20` đã là `csv_name: str = None`,
  `data_preparation.py:21-22` đã là `token=` và `override=False`, và cả
  hai file đều không bị sửa theo `git status`. Tìm `csv_name` khắp repo
  cũng không thấy định nghĩa nào mang mặc định `"epitopes.csv"`. Thực tế
  chỉ có 2 chỗ sửa mã nguồn: `data.py` zeros 1280→1 và `trainer.py`
  k_list. Ô setup Kaggle cũng chỉ có 3 lệnh `patch()`, trong đó lệnh
  `loading.py` rơi vào nhánh "đã vá từ trước, bỏ qua" nên không làm gì,
  và `data_preparation.py` không có trong ô setup. Mục 8 giữ nguyên vì
  đã đóng băng; bảng đúng là 2 dòng cuối của nó.
- 2026-11-21: Hàm `patch()` trong ô setup Kaggle ném `SystemExit` ở nhánh
  `else` khi không tìm thấy đoạn cần vá, và `assert count == 1` khi tìm
  thấy. Nên không bản vá nào có thể âm thầm không áp. Ô setup chạy xong
  và in `env.json`, vậy hai bản vá thật đã áp — đây là bằng chứng TRỰC
  TIẾP. ĐÍNH CHÍNH: trước đó mình đã nêu khả năng `patch()` im lặng bỏ
  qua và nói bằng chứng cho bản vá 3 chỉ là gián tiếp (bước k-opt mất 0.7
  phút). Lo ngại đó không có cơ sở.
- 2026-11-21: **Lát cắt val phụ thuộc `PYTHONHASHSEED`, không chỉ phụ
  thuộc seed.** Chi tiết và số đo ở mục 10 phép kiểm 1. Ghi ở đây hai
  hệ quả cho cách đọc kết quả. Một: comment `data.py:1258`
  `# Set random seed for reproducible split` là sai — đây là chỗ doc/code
  lệch thứ sáu của repo, đã thêm vào CLAUDE.md. Hai: vì val split là hàm
  của seed, mỗi seed đổi CẢ khởi tạo trọng số VÀ lát cắt train/val. Nên
  trung bình của 15 cặp đang lấy trung bình trên hai nguồn biến động chứ
  không chỉ trên khởi tạo, và khoảng tin cậy ở mục 4 phải được đọc là
  "chênh lệch trung bình trên phân bố của cả khởi tạo và lát cắt". Điều
  này làm kết luận TỔNG QUÁT HƠN, không làm nó yếu đi, nhưng phải nói
  đúng như vậy trong báo cáo.
- 2026-11-21: Lát cắt val chia ở mức protein (`data.py:1243-1274` nhóm
  theo `pdb_id_chain_id` rồi chia cả protein), nên region của cùng một
  protein không nằm cả train và val. Ghi lại vì trong lúc đọc code mình
  đã nghi ngược lại; không phải giới hạn.
- 2026-11-21: SUY LUẬN, CHƯA ĐO: `data.py:1259` gọi `torch.manual_seed(seed)`
  trong lúc nạp dữ liệu, tức TRƯỚC khi model được tạo (`trainer.py:155`),
  và sau dòng đó chỉ có `random.shuffle` dùng RNG của python chứ không
  dùng RNG của torch. Nếu không có gì khác tiêu thụ RNG torch ở giữa thì
  ở cùng seed, khối EGNN của hai nhánh được khởi tạo y hệt nhau (vì bản
  vá D đặt `region_gru` SAU khối EGNN), làm cặp seed chặt hơn thiết kế
  ban đầu. CHƯA ĐO. Cách đo rẻ: in checksum trọng số EGNN ở cả hai nhánh
  cùng seed trong smoke test. Không được viết điều này vào báo cáo trước
  khi đo.
- 2026-11-21: Tiêu chí của mục 10 phép kiểm 2 viết ban đầu là "đảo thứ
  tự nút, đầu ra phải không đổi". Ngược. Đồ thị bất biến với thứ tự nút
  nên baseline mới không đổi; BiGRU đọc chuỗi nên đầu ra PHẢI đổi, và
  nếu nó không đổi thì nhánh mới vô nghĩa. Mục 10 giữ nguyên câu gốc kèm
  ghi chú trỏ về đây, không sửa lặng lẽ. Phép kiểm đã chạy theo tiêu chí
  đúng.
- 2026-11-21: **Đường dự phòng của eval có thể âm thầm vứt bỏ region.**
  `antigen.py:1020` bắt lỗi của đường chạy theo batch rồi chuyển sang xử
  lý từng graph một (`:1027-1029`), đưa thẳng một `Data` đơn vào model.
  Khi đó `covered_indices` là list phẳng các số nguyên chứ không phải
  list của list, nên `RegionBiGRU` bản đầu sẽ ném lỗi. Lỗi đó bị
  `except Exception as e2` ở `:1044` bắt, region bị bỏ qua, và thông báo
  chỉ in khi `verbose=True` — mà `results.py:66` gọi với `verbose=False`.
  Hậu quả nếu không sửa: region bị loại lặng lẽ, CHỈ ở nhánh BiGRU, nên
  hai nhánh được chấm trên hai tập region khác nhau mà không có dòng lỗi
  nào. Đã sửa: `RegionBiGRU.forward` nhận cả hai dạng `covered_indices`
  và xử lý `batch is None`. Ghi lại ở đây vì đây là loại hỏng mà kế
  hoạch này được viết ra để chặn.
- 2026-11-21: `get_model` (`RoBep.py:529-532`) lặng lẽ lấy giá trị mặc
  định cho mọi tham số không có trong argparse, không cảnh báo. Gõ sai
  tên cờ `--use_region_gru` sẽ cho ra một run baseline mà tưởng là
  BiGRU. Chặn bằng phép kiểm số tham số trong log (xem CLAUDE.md).
- 2026-11-21: Phát hiện đường dựng cache bỏ qua lọc `zero_ratio`, trong
  khi đường nạp cache có lọc. Đã thành quy tắc S3 ở mục 7 và giới hạn 9
  ở mục 11. Phát hiện này đến TRƯỚC khi freeze nên được đưa thẳng vào
  kế hoạch, không phải sửa sau freeze.
- 2026-11-21: Lần chạy đo ngân sách (2 epoch, seed 0) kết thúc bằng
  `evaluate_model(split="test")` do `trainer.py:331-341` luôn gọi nó. Vì
  vậy `measure_r18.log` CÓ chứa metric trên tập test. Những con số đó
  đến từ một mô hình huấn luyện 2 epoch, KHÔNG phải kết quả, và KHÔNG
  được ghi vào `runs.jsonl` hay báo cáo ở bất cứ đâu. Thứ duy nhất lấy
  từ lần chạy đó là thời gian, bộ nhớ, và xác nhận rằng bản vá 3 hoạt
  động (log chỉ in một dòng `Testing k=7...` thay vì 14 dòng).
- 

### 2026-11-24 — Mã cắt tập train không nằm trong repo

Logic cắt tập train (sai lệch S2), tính `train_hash` và `split_fp` trước đây chỉ
tồn tại trong ô setup của notebook Kaggle, không có trong repo. Nghĩa là SHA đã
ghim **không** quyết định toàn bộ code, trái với mục đích ghi ở đầu
`apply_patches.py`, và không ai clone repo về mà chạy được.

Đã chuyển thành `prepare_run.py`, commit `611b6b9`. Logic cắt tập con, cách băm,
`check_cache` và khối xoá cache cũ giữ nguyên văn; các chỗ đổi được đánh dấu
`[DOI]` trong code.

Xác minh trên máy 24gb, Python 3.13.14, N=250: `train_hash = 82a241897ca0` và
`split_fp = 718d6edf9aee` — trùng giá trị đo trên Kaggle.

### 2026-11-24 — Python 3.13.14 và 3.13.16 cho cùng lát cắt val

Đo trên máy 24gb: Python 3.13.14 cho `split_fp = 718d6edf9aee`, bằng giá trị của
Kaggle Python 3.13.16. Nên `EXPECT_PY` trong `prepare_run.py` nhận cả hai phiên
bản, không phải một.

Không suy rộng cho phiên bản khác. 3.10.22 đã biết là **khác** (xem mục này ngày
2026-11-21). 3.13.18 chưa đo.

### 2026-11-24 — `3u4e_J` thiếu file: trần N do dữ liệu là 428

`3u4e_J` nằm trong danh sách train của `data_splits.json` nhưng **không có file**
ở cả `antigen_sphere`, `rsa` lẫn `pdb`. Tập train công bố là 574, thực dùng được
là **573**.

Vị trí của nó sau `sorted(tuple(...))` rồi `Random(12345).shuffle()` là **428**,
nên `N_TRAIN >= 429` sẽ kéo nó vào và hỏng lúc dựng cache.

**Trần N do dữ liệu = 428**, chặt hơn trần RAM ước tính. Muốn vượt thì phải loại
`3u4e_J` khỏi danh sách train và ghi lại ở đây.

`prepare_run.py` có thêm một phép kiểm không có trong ô setup Kaggle: mọi antigen
trong tập train đã cắt phải có đủ `sphere`, `rsa`, `pdb`; thiếu thì dừng và liệt
kê ra.

### 2026-11-24 — Đếm lại dữ liệu trên bản tải về máy 24gb

`antigen_sphere`, `embeddings/esmc` và `coords` đều 755 và **trùng khít** nhau.
`rsa` có 757, thừa `5i9q_B` và `5i9q_C`. `pdb` có 711 vì đặt tên theo mã PDB
không kèm chuỗi — 711 mã PDB duy nhất suy ra từ 755 tên chuỗi, khớp đúng.

`embeddings/` **không có** thư mục `esm2` — xác nhận lỗi im lặng #2 trên bản dữ
liệu này. Code vẫn dựng đường dẫn tới nó ở `data.py:526`.

Antigen không thuộc train lẫn test: **38**, không phải 37. Con số 37 trước đây
tính bằng phép trừ `755 − 718`; phép trừ đó bỏ sót việc `3u4e_J` nằm trong 718
nhưng không có file. train giao test = 0, không có rò rỉ.

### 2026-11-24 — Khoá ghi `data_splits.json` bản gốc

Bản gốc `~/tai_robep/robep-data/epitopes/data_splits.json` trên máy 24gb đặt chỉ
đọc (`chmod 444`), sha256 `7e3be7ff...3338`, bản sao ở `epitopes.goc`.

Lý do: `prepare_run.py` (và ô setup Kaggle trước đó) **ghi đè file này tại chỗ**.
Trên Kaggle vô hại vì mỗi phiên chép lại từ `/kaggle/input`; trên máy thường thì
không. Nếu bản gốc bị ghi đè xuống 250 thì lần chạy sau với N lớn hơn sẽ **không
cắt lại** (vì `len(full)` không còn `> N`) và âm thầm train trên 250.

`prepare_run.py` có assert bản gốc còn 574; khoá ghi là lớp chặn thứ hai.

### 2026-11-25 — CHỐT N_TRAIN = 350

Giá trị của mốc này:

    N = 350 : train_hash = b528ab30425f | split_fp = 64762782e8e2
    cache   : train_dataset_complete.h5 40.617 mẫu (8,37 GiB)
              test_dataset_complete.h5  17.759 mẫu (3,67 GiB)

Ghi lại để đối chiếu, **không dùng**:

    N = 250 : train_hash = 82a241897ca0 | split_fp = 718d6edf9aee
    N = 420 : train_hash = c2ccce3ebeeb | split_fp = a572251c0aaf

Lý do chọn 350 thay vì 250: 250 được chọn khi trần là Kaggle 30 GiB, trần đó
không còn ràng buộc khi có máy 24gb. Nhiều dữ liệu train hơn giảm nguy cơ
inconclusive giả ở mục 5.

Lý do không lên 420: dựng cache ở 420 ước ~25,3 GiB so với ~24 GiB trống trên máy
24gb, và máy này **không rào được bộ nhớ** (xem mục dưới). 420 chỉ thêm 20% dữ
liệu so với 350, trong khi 250→350 đã thêm 40%.

### 2026-11-25 — Số đo RAM ở N=350 trên máy 24gb

| | Dựng cache | Nạp cache |
|---|---|---|
| `Data loading time` | 1473,16 giây | 151,63 giây |
| Train / Val / Test | 16.206 / 8.204 / 17.759 | 10.887 / 5.579 / 9.472 |
| RAM tiến trình | ~22,7 GiB (suy ra) | **17,0 GiB** (đo Pss) |
| VRAM | 8.216 MiB | 8.422 MiB |

RAM lúc dựng suy ra từ 28,1 GiB toàn máy trừ nền 5,4 GiB; đo bằng bản script chưa
tách tiến trình. RAM lúc nạp đo trực tiếp bằng Pss của cây tiến trình, không lẫn
tiến trình của người khác.

Hai cách đo khớp nhau ở lần nạp: 23,5 − 6,8 = 16,7 so với 17,0 đo trực tiếp.

30 lần chạy đi đường **nạp**, nên con số chi phối là **17,0 GiB**.

### 2026-11-25 — S3 tái hiện, có số

Lần dựng cho `Test samples = 17.759`, bằng đúng số đồ thị thô trong cache. Lần nạp
cho `9.472`, bằng đúng con số ở N=250 trên Kaggle (tập test cố định 144 antigen,
không phụ thuộc N).

Xác nhận: đường **dựng** không áp `zero_ratio`/`undersample`, đường **nạp** thì
có. Lần chạy dựng cache train trên tập dữ liệu khác lần chạy nạp cache.

Hệ quả: **không được dùng lần chạy dựng cache làm kết quả.** Dựng cache xong phải
chạy lại để lần chạy thật đi đường nạp.

### 2026-11-25 — Không chạy song song được trên máy 24gb

Hai tiến trình ở N=350 cần 2 × 17,0 = 34 GiB; máy có 30,7 GiB. Ở N=250 cũng vượt:
2 × ~14,5 = 29 GiB cộng nền.

**Quy tắc chạy song song ở mục 7 không dùng được trên máy này.** 30 lần chạy phải
tuần tự. `ran_parallel` trong `runs.jsonl` luôn là `false`.

### 2026-11-25 — `torch.get_num_threads()` ra 4, không phải 2

Mục 7 ghi số luồng CPU thực tế là 2 và yêu cầu mỗi run in ra con số đó. Trên máy
24gb (24 nhân) nó ra **4**, dù `OMP_NUM_THREADS=4` giống hệt.

Không ảnh hưởng so sánh baseline↔BiGRU nếu cả hai nhánh đều chạy ở 4. Nhưng kết
quả máy 24gb **không ghép thẳng được** với kết quả Kaggle. Vì vậy toàn bộ 30 lần
chạy đặt trên máy 24gb.

### 2026-11-25 — Sự cố: máy 24gb sập do tiến trình mồ côi

Ngày 24/11 khoảng 20:49 máy ngừng phản hồi và offline cho tới khi được khởi động
lại sáng 25/11.

Nguyên nhân: script đo dừng tiến trình train bằng cách giết **tiến trình cha**,
không giết cây tiến trình. Các worker của dataloader thành mồ côi và giữ ~22 GiB.
Lần chạy kế tiếp khởi động trên 3,3 GiB còn lại, RAM cạn, OOM killer giết lan ra
cả `tailscaled`.

Không mất dữ liệu: cache đã dựng xong trước đó, kiểm lại sáng 25/11 vẫn lành.

Đã sửa: tiến trình con chạy trong nhóm tiến trình riêng (`start_new_session`),
khi dừng thì giết cả nhóm bằng `SIGTERM` rồi `SIGKILL`; sau khi dừng tự kiểm RAM
có được trả lại không; và từ chối khởi động nếu RAM trống dưới ngưỡng
(`--min-free`, mặc định 20 GiB). Đã kiểm trên máy thật: RAM trả lại đủ
(23,9 GiB trước và sau).

### 2026-11-25 — Không rào được bộ nhớ trên máy 24gb

`systemd-run --user --scope -p MemoryMax=1G` **không có tác dụng**: tiến trình thử
xin tới 3000 MB vẫn chạy hết, không bị chặn. Nguyên nhân thường gặp là systemd cấp
người dùng không được giao quyền điều khiển bộ nhớ ở cgroup.

Nghĩa là trên máy này **không có lưới an toàn** cho các lần chạy ngốn RAM. Lớp bảo
vệ duy nhất là ngưỡng `--min-free` trong script và việc không chạy song song.

### 2026-11-27 — Nhánh BiGRU không train được với cuDNN; tắt cuDNN chỉ quanh GRU

**Sự cố.** Smoke BiGRU (25/11 16:19, `~/tai_robep/smoke_bigru.txt`) sập ở epoch 1:
`NotImplementedError: the derivative for '_cudnn_rnn_backward' is not implemented`.
Đường lỗi: `trainer.py:609 _train_epoch` → `loss.py:622 update_gradnorm_weights` →
`gradnorm_loss.backward()`. GradNorm cần đạo hàm bậc hai; GRU của cuDNN không hỗ trợ.
Nhánh baseline không có GRU nên không gặp. Với mã ghim `aa0689ab`, **0/15 run BiGRU
hoàn thành được**.

**Các hướng đã cân nhắc.** (a) tắt cuDNN chỉ quanh forward của GRU; (b) tắt cuDNN cả
hai nhánh; (c) tắt GradNorm cả hai nhánh; (d) cài GRU không dùng cuDNN.
**Trưởng nhóm chọn (a).**

**Bằng chứng cho (a)** — đo 27/11 trên máy 24gb, torch 2.11.0+cu130, cuDNN 91900,
RTX PRO 4000 Blackwell; GRU 2 chiều, đầu vào packed, độ dài [10,7,5,3]:
- cuDNN bật: tái hiện đúng lỗi trên. cuDNN tắt chỉ trong forward: đạo hàm bậc hai chạy được.
- So với chuẩn float64 trên CPU: GRU không cuDNN lệch **1,268e-7**; GRU cuDNN lệch **3,600e-4**.
- Nguyên nhân chênh: `torch.backends.cudnn.rnn.fp32_precision = "tf32"` (mặc định trên máy).
  Tắt `torch.backends.cudnn.allow_tf32` **không** đổi kết quả (vẫn 3,600e-4).

Nghĩa là hai bản là **cùng công thức GRU**, khác độ chính xác. Baseline không có GRU nên
không bị đụng tới; EGNN và phần dùng chung chạy y hệt ở hai nhánh. Hai nhánh vẫn chỉ
khác nhau ở việc có GRU hay không.

**Thay đổi mã.** `src/bce/model/RoBep.py`, `RegionBiGRU.forward`: bao `self.gru(packed)`
bằng `torch.backends.cudnn.enabled = False` và trả lại giá trị cũ trong `finally`.
Chỉ đổi đúng cờ `enabled`. **Mã ghim mới là commit chứa ghi chú này**; phép kiểm
"mã nguồn không lệch" phải so với commit đó thay cho `aa0689ab`.

**Ghi vào báo cáo.** GRU của nhánh BiGRU tính ở FP32 đầy đủ, không phải TF32 như mặc định
của cuDNN. Nhánh BiGRU chậm hơn mỗi epoch — **chưa đo**.

### 2026-11-27 (bổ sung) — SHA ghim mới là 61462c3

Ghi chú cùng ngày ở trên viết "mã ghim mới là commit chứa ghi chú này", nên không
thể chứa SHA của chính nó. Giá trị thật:

    61462c30adeadba2a637b7029f33fb62942f70c8

Lệnh kiểm mã nguồn không lệch từ nay dùng SHA này thay cho `aa0689ab`:

    git diff --exit-code --stat 61462c30adeadba2a637b7029f33fb62942f70c8 HEAD -- src/ main.py

`experiments/config.py:12` (`PINNED_SHA`) đã đổi theo. `config.py:65` buộc mọi cấu
hình phải khớp hằng số đó, nên sửa giá trị trong file JSON là không đủ.

### 2026-11-27 — `patch_hash`: định nghĩa mới, giá trị cũ không tái hiện được

Mục 7 ghi `sha256 các bản vá (patch_hash) = 1e855bac91ea`. **Không tái hiện được.**
Đã thử 22 cách băm, trên cả fork lẫn repo gốc `YitaoXU/RoBep` tại `eef59a3` sau khi
áp đúng hai bản vá bằng chính logic của `apply_patches.py`. Hai file sau khi vá giống
nhau từng byte ở hai nơi, nên chỗ sai lệch là **cách tính**, không phải nội dung file.
Notebook Kaggle bản hiện tại không còn tính giá trị này: ô 1 ghi "KIEM code, khong va,
bon dong nay thay cho ba lenh patch() cu". Giá trị cũ đến từ một phiên bản đã bị thay.

Định nghĩa mới, tái lập được bằng tay:

    patch_hash = sha256("|".join(sorted(f"{đường_dẫn}:{sha256(nội_dung_file)}")))[:12]

trên đúng hai file của hai bản vá đã áp ở mục 8:

    src/bce/data/data.py     39746ce8a180a441787bdebe36898188f5a535ff993bf709c8930a0c41880a55
    src/bce/utils/trainer.py 81fcb0cbce8ded3b4a1bf2a1343c2f15fc17d2759f324fdc1f3f71da9cd5ef08
    patch_hash               6402bcd66449

Không gồm `RoBep.py`: trạng thái file đó đã nằm trong `source_sha`, đưa vào đây là đếm
hai lần. Chưa có run thật nào mang giá trị cũ nên không có bản ghi nào cần khớp ngược.

**Giới hạn:** giá trị này không chứng minh cache và các số đo trước đây được tạo bằng
đúng hai bản vá này. Nó chỉ bảo đảm từ nay mọi run chạy trên đúng nội dung đó.

### 2026-11-27 — `data/region_cache/manifest.json` là file mới

`preflight.py:139-148` đòi file này để tính `cache_hash`; trước đây nó không tồn tại.
Nội dung gồm `train_hash`, `radius`, `provenance`, và `files` cho hai split với
`sha256`, `num_samples`, danh sách antigen.

    cache_hash = e0e74d3f043799f2bc1fd1db9e77accd20eb63e1737539b22de0b41f8dcf45d3

Xác nhận độc lập khi dựng: cache train chứa **đúng 350 antigen**, cache test chứa
**đúng 144 antigen**, đếm bằng cách duyệt từng graph trong 58.376 graph.

`provenance` chỉ ghi sự kiện đo được từ đĩa (kích thước, mtime, sha256, số antigen,
tên máy). Lệnh đã tạo ra cache ngày 24/11 **không xác minh được** vì không có log, và
điều đó được ghi thẳng trong chính manifest thay vì bỏ trống.

### 2026-11-27 — `trainer.py:22` đặt 12 luồng CPU; con số 2 ở mục 7 đo sai chỗ

Mục 7 ghi "số luồng CPU thực tế là 2" và yêu cầu mỗi run in ra con số đó. Bàn giao
phiên trước đo được 4. **Cả hai đều đo ngoài tiến trình train.**

`src/bce/utils/trainer.py:22` có `torch.set_num_threads(12)` chạy ngay khi import. Đo
được: `python -c "import torch, bce.utils.trainer; print(torch.get_num_threads())"`
trả về **12**. Còn `python -c "import torch; print(...)"` trả 4, vì chưa import trainer.

`worker.py:245` của runner đặt `set_num_threads(2)` **sau** mọi import rồi kiểm lại,
nên 30 run qua runner sẽ chạy ở 2 luồng. Hệ quả: hai run đo bằng `main.py` hôm nay
chạy ở 12 luồng (15,3 phút cho `base` 53 epoch, 21,7 phút cho `bigru` 65 epoch) và
**thời lượng đó không chuyển sang được cho runner**. Hệ số chậm chưa đo.

### 2026-11-27 — cờ `--k_list 7` còn giữ cổng gác đánh giá

`worker.py:73-74` đòi `kwargs["k"] == 7` và `kwargs["radius"] == 18.0` ở **mọi** lời
gọi đánh giá, kể cả validation. `trainer.py:339` truyền `k=optimal_k`, mà `optimal_k`
chỉ bằng 7 khi chạy với `--k_list 7`. Nên thiếu cờ này thì cổng gác từ chối cả lời gọi
validation và **run hỏng hẳn**, chứ không phải chỉ mất tính so sánh như mục 8 mô tả.

### 2026-11-27 — `np.float64`: validator từ chối mọi run thật nếu không vá

Đo được trên máy 24gb, scikit-learn 1.6.1:
`type(average_precision_score(...))` là `numpy.float64`. Trong khi
`artifact_validator.py:71` kiểm `type(metric) in (float, int)` — kiểm kiểu chính xác,
không phải `isinstance`. Nên **mọi run thật đều bị finalizer từ chối**.

Đã vá bằng `as_evaluator_float()` ép kiểu ngay tại chỗ đọc kết quả evaluator, giữ
nguyên độ nghiêm ngặt của `require` ở dòng 71. Không dùng `isinstance` vì `np.float32`
không kế thừa `float` và chỉ có khoảng 7 chữ số thập phân, không đủ cho phép so
`rel_tol=1e-12` ở dòng 96. Không import numpy vì câu đầu file ghi module này độc lập
với torch và sklearn; kiểm kiểu bằng `t.__module__` và `t.__name__`.

### 2026-11-27 — Mở khoá chạy thật (Phase 6B/6C) và 9 phê duyệt

`production.require_runtime()` trước đây `raise RealExecutionLocked` vô điều kiện.
Đã mở bằng một hằng số mã nguồn `RELEASED = True`, giữ đúng yêu cầu của ranh giới đó:
không đọc JSON, không đọc biến môi trường, không có cờ dòng lệnh. Khoá lại = đổi `False`.

Cơ sở an toàn: mọi lời gọi `require_runtime()` đều nằm **sau** `validate_request()`,
tức sau khi `load_handoff()` đã kiểm xong 9 phê duyệt, cấu hình, manifest, 144 nhãn
test, 576 file kiểm kê, `cache_hash`, `patch_provenance` và xác minh mã nguồn. Xem
`train_worker`, `finalizer`, `evaluation_worker` trong `production.py`. Mở chốt này
**không** bỏ qua cổng gác.

    bundle_sha256      bed79083d4b956adc80a9f12947ca9fe744a1480feda4070dacbdd2a4c70a91c
    configuration_hash 3e681e1e73889ad5b9b943b00d31f99b9325f4bd20635a3fc00713cf91d5ac27
    manifest_hash      4886678cef6c1ef6c4eebb7c2280adac2898475a794e024dce44922e157c5ffe
    runner_hash        7abf960da9fa0ca950e85d31ec102890694651e3e57037b22c4f8d76e41f65ee
    evidence_sha256    34a8e1d2a8212f447edd8a1d86f99db7454adc91fd9b71be728162a864801ef5

`bundle_sha256` phải được cung cấp độc lập cho `load_handoff` mỗi lần chạy.

Người ký: **Trần Tấn Tài**. Bằng chứng:
`experiments/PRODUCTION_EVIDENCE_2026-11-27.md` (168 dòng), phân loại từng mục trong 9
mục theo `[ĐO ĐƯỢC]` / `[SOÁT MÃ NGUỒN]` / `[CHƯA KIỂM THỰC NGHIỆM]`.

**Hai mục `resource_policy` và `runtime_acceptance` chưa có bằng chứng thực nghiệm.**
Chúng được ký trên cơ sở soát mã nguồn, vì thiết kế của runner không cho chạy trước khi
ký. **Run đầu tiên qua runner là phép nghiệm thu.** Nếu nó lộ ra lỗi thì đặt
`RELEASED = False` và thu hồi phê duyệt; không kết quả nào được dùng.

### 2026-11-27 — Checkpoint lưu `np.float64`; run nghiệm thu đầu tiên thất bại

Run nghiệm thu đầu tiên qua runner (`RUN_base_seed00_bee1527…`) huấn luyện xong, lưu đủ
checkpoint, và ghi `completion.json` với `evaluation_events` đúng bằng
`['validation','test_deferred','test_deferred']` — khớp kỳ vọng ở
`tests/test_production.py:122`. Nhưng `phase` là `failed`, `exit_code` 2, `failure_reason`
là `UnpicklingError` của `torch.load`.

Cơ chế: torch 2.11 đặt `weights_only=True` làm mặc định. `experiments/worker.py:180` đọc
checkpoint với `weights_only=True`, và `experiments/artifact_validator.py:34` ghi rõ "no
fallback". Trường `threshold` trong checkpoint là `np.float64` nên bị từ chối.

Nguồn rò: `src/bce/utils/metrics.py:200` sinh `np.linspace(0.01, 0.99, num_thresholds)`;
dòng 217 gán một phần tử của mảng cho `best_threshold`; dòng 219 trả về. Giá trị trong
checkpoint là `0.1485858585858586` = `0.01 + 14 * 0.98/99`. Dòng 203 khởi tạo
`best_threshold = 0.5` là `float` Python, nên kiểu của trường này phụ thuộc vào dữ liệu.

Quét đệ quy toàn bộ checkpoint cho **đúng một** numpy scalar, ở `['threshold']` cấp cao
nhất; `model_state`, `config`, `model_class`, `version` đều sạch. Đã vá trong `torch.save`
của `src/bce/model/RoBep.py`: `'threshold': float(threshold)`. `float(np.float64(x))`
chính xác từng bit (cả hai là IEEE-754 binary64) nên không làm đổi chỉ số nào.

Không dùng `torch.serialization.add_safe_globals`: `weights_only=True` ở `worker.py:180`
là biên an toàn có chủ ý. Để nguyên `src/bce/model/baseline.py` (cùng lỗi, không nằm trên
đường chạy vì `model_class` là `RoBep`) và `metrics.py:134`, `:141` (còn `np.float64` do
sklearn trả về, chưa gây lỗi quan sát được).

### 2026-11-27 (bổ sung 2) — SHA ghim mới `b1e9676`, kèm `data_splits.json`; cài `nvidia-ml-py`

Bản vá trên tạo commit `b1e9676d98b7ce444eb992422120941fd0194edd`. Mã ghim chuyển từ
`61462c3`. Lệnh kiểm mã nguồn không lệch từ nay:

    git diff --exit-code --stat b1e9676d98b7ce444eb992422120941fd0194edd HEAD -- src/ main.py

Năm chỗ đã đồng bộ: `config.py:12`, `experiment_config.json:61`,
`experiment_config.example.json:9`, `production_config.template.json:61`, `README.md:70`.
File example là **bắt buộc** đổi chứ không phải dọn dẹp: `tests/test_experiment_runner.py:20`,
`tests/test_preflight.py:51` và `tests/test_pipeline.py:24` nạp nó qua `load_config`, mà
`config.py:65` buộc `source_sha` khớp `PINNED_SHA`.

Commit kèm `data/epitopes/data_splits.json`. Cây làm việc dùng tập train **350 antigen** từ
25/11 trong khi bản trong git có 574; so ở mức đối tượng JSON, 350 là tập con thật sự
(không phần tử lạ), tập test trùng khớp hoàn toàn 144 antigen cả hai bên. Trước commit này,
lấy repo ở mã đã ghim sẽ nhận 574 và **không tái lập được**, vì `split_fp` chỉ là dấu vân
tay chứ không phải dữ liệu. Sáu file khác trong `data/` chỉ khác kiểu kết dòng (CRLF), kiểm
bằng `git diff --ignore-all-space`; để nguyên, không commit.

Lỗi thứ hai mà run nghiệm thu lộ ra: `train_resources.json` ghi `errors` chứa
`No module named 'pynvml'`, `gpu` null, `peak_vram_mib` null, `measurement_status`
`unavailable`. `finalizer.py:94` đòi `bool(vram)` và `bool(seen_gpu)` nên **mọi run sẽ chết
ở bước kết thúc**. Vá không sửa một dòng code: cài `nvidia-ml-py==13.615.71` vào venv bằng
`uv pip install --python .venv/bin/python --no-deps`. Khối `versions` của cấu hình không
đổi. Kiểm chứng ở mức NVML: driver 595.91.07, `nvmlDeviceGetComputeRunningProcesses_v3`
trả về per-process thật.

Gói đã được **thu hồi và ký lại**:

    bundle_sha256      bd0cb921e542bc893a508d23971fc8c1bef695b6c9ad8a1c1034efe7bb530a38
    configuration_hash fa3e0791944b8d96ef6049f5687a8ecd1487ce35763ea47a03ebf94b16eecb9b
    manifest_hash      d13a600a913eb1ff84b9311e39857b5769fc20ca305913b2c9ef1fff3d79bbf2
    runner_hash        437ad553a99ebd4cce87a4084d89c039e3ead35b259031abdb6b1b21cf3d7138
    evidence_sha256    ace7e9e3500d7a43cc314a60bc61a82fddef258c4d579c59c6593bb6e65a0f22

Bài học vận hành, có số đo: **RSS từ `ps` phóng đại bộ nhớ thật** ở bốn trường hợp trong
ngày — trần của worker, `qdrant`, phép trừ ngân sách RAM, và `vscode-server`. `qdrant` hiện
RSS 6096 MiB nhưng `docker stats` cho 500,7 MiB. Từ nay mọi quyết định về bộ nhớ chỉ dựa
trên `MemAvailable` và `docker stats`.

### 2026-11-28 — Kết quả: 30 run hoàn tất, tiêu chí dừng kích hoạt

Loạt 30 run chạy liền mạch đêm 27 rạng 28/11 trong workspace `/home/tahuuloc/robep_runs`:
`steps` 58 (28 buốc train còn lại cộng 30 lượt `final_eval`), `completed` 30, `state`
`complete`, `reason` null, không attempt nào phải chạy lại. Đủ 30 file
`resource_evidence.json`. `MemAvailable` thấp nhất cả đêm 7,6 GiB; không có lần ngắt khẩn
cấp nào của canh gác.

Số đo mỗi nhánh (seed 0, qua runner, 2 luồng CPU):

    base   train  774,3 s   dinh RAM 17688,99 MiB   dinh VRAM  9616,0 MiB
    bigru  train 1213,5 s   dinh RAM 17681,57 MiB   dinh VRAM 11136,0 MiB

`bigru` chậm hơn `base` **56,7%**. RAM hai nhánh bằng nhau vì 17 GiB đó là cache đồ thị của
tập dữ liệu (27.353 graph), không phải tham số mô hình.

AUPRC trên tập test — lưu ý là **micro**, vì `results.py:94-153` gộp toàn bộ residue của
mọi antigen rồi mới tính. 15 cặp:

    mean d             -0,005743      (d = bigru - base)
    do lech chuan       0,013679
    sai so chuan        0,003532
    t(0,975; df=14)     2,144787      (scipy)
    KTC 95%            [-0,013319 ; +0,001832]
    trung binh base     0,247388
    trung binh bigru    0,241644

**Tiêu chí dừng `mean d < +0,002` đã kích hoạt.** Mạnh hơn thế: cận trên của khoảng tin cậy
(+0,001832) vẫn **dưới** +0,002, nên mức cải thiện tối thiểu đặt ra từ đầu bị loại trừ ngay
cả ở đầu lạc quan nhất của dữ liệu. Khoảng tin cậy có chứa 0, nên **không** kết luận được
rằng `bigru` tệ hơn một cách có ý nghĩa thống kê; phát biểu đúng là **không có bằng chứng
cho cải thiện**.

Theo kế hoạch đã đóng băng, nhánh RegionBiGRU dừng tại đây.

Các artifact đã niêm phong **không được sửa nữa**: `experiments/*.py` (`runner_hash`),
`experiment_config.json` (`configuration_hash`), `production_manifest.json`
(`manifest_hash`), `PRODUCTION_EVIDENCE_2026-11-27.md` (`evidence_sha256`),
`production_handoff.json` (`bundle_sha256`). Toàn bộ 30 run đã sinh ra dưới đúng các hash
đó, nên sửa bất kỳ file nào trong số này sẽ làm chữ ký không còn khớp dữ liệu.
