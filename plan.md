# plan.md — RoBep gốc vs RoBep + RegionBiGRU

**Trạng thái: CHƯA FREEZE.** Còn thiếu 2 mục: số seed N (mục 6) và 3 phép
kiểm chứng bắt buộc (mục 10). Điền xong 2 mục đó mới freeze.
Mọi thay đổi sau khi freeze phải ghi vào mục 12 kèm ngày và lý do.

Ngày tạo: 2026-11-16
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

    Số seed mỗi nhánh N = ____        <- ĐIỀN SAU KHI ĐO
    Danh sách seed      = 0 .. N-1    <- giống hệt nhau ở cả hai nhánh
    Tổng số run         = 2N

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

Đo được từ lần chạy đo:
    Dựng cache train (250 protein, 1 bán kính) : ____ phút
    Mỗi epoch                                   : ____ phút
    Khối tối ưu k                               : ____ phút
    RAM đỉnh                                    : ____ GiB / 30 GiB
    Ước tính một run đầy đủ                     : ____ giờ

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
      sha256 danh sách train = ____________  <- ĐIỀN SAU LẦN CHẠY ĐẦU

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

- [ ] **Tập val có tái lập được không.** `data.py:1253-1264` shuffle một
      `set`, nên thứ tự trước khi shuffle có thể khác nhau giữa các tiến
      trình dù cùng seed. Đã chặn bằng `PYTHONHASHSEED=0` trong môi
      trường của tiến trình train (mục 7). CÒN PHẢI KIỂM CHỨNG: chạy 2
      tiến trình riêng biệt cùng seed, in danh sách protein của val, so
      sánh. Nếu vẫn khác nhau thì phải sắp xếp danh sách trước khi
      shuffle (thêm một bản vá nữa).
- [ ] **Thứ tự residue trong RegionBiGRU.** Sơ đồ v2 ghi rõ: đồ thị bất
      biến với thứ tự nút nhưng BiGRU thì không. Phải sắp theo
      `covered_indices` nhất quán giữa train và inference. Viết một test
      riêng: cùng một vùng, đảo thứ tự nút đầu vào, đầu ra phải không đổi.
- [ ] **Vùng chỉ có 1 residue.** Chuỗi dài 1, không có khoảng nhảy. Kiểm
      tra không lỗi và không trả về NaN.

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
4. **Confound số tham số.** RegionBiGRU thêm ~330k tham số và nới
   `node_classifier` từ 1538→769 thành 1794→897. Nếu BiGRU thắng, chưa
   tách được "nhờ BiGRU" với "nhờ model to hơn". Nếu ngân sách cho phép,
   thêm nhánh đối chứng cùng số tham số.
5. **Huấn luyện ở một bán kính và trên 250 protein** (sai lệch S1 và S2,
   mục 7). Số tuyệt đối sẽ thấp hơn bài báo và không dùng để so với kết
   quả công bố. So sánh giữa hai nhánh không bị ảnh hưởng vì cả hai dùng
   đúng cùng một tập dữ liệu và cùng cấu hình.
6. **Cache region không mang danh sách train trong tên file.**
   `data.py` đặt tên `region_cache/sphere_r{radius}/train_dataset_complete.h5`,
   nên nếu danh sách train đổi mà cache cũ còn đó thì code nạp lại cache
   cũ, không báo gì. Ô setup chặn bằng một file dấu `.train_hash`: hash
   khác thì xoá cache. Phải giữ cơ chế này trong mọi lần chạy.
7. **Cache hỏng không báo lỗi.** `data.py:681-684` nuốt ngoại lệ khi đọc
   cache và trả về `data_list = []`. Train trên dataset rỗng vẫn chạy và
   vẫn in ra con số. Phải kiểm `len(dataset) > 0` trước mỗi lần train.
8. **Tài liệu trong repo lệch với code ở ít nhất 4 chỗ** (`"Save best F1
   model"` nhưng lưu theo MCC; help `--val` ghi "combine train+val" nhưng
   lấy test làm val; banner và thông báo ghi k=[1..7] nhưng code duyệt
   [1..14]; type hint `-> pd.DataFrame` nhưng trả về tuple). Trong repo
   này chỉ tin code, không tin comment.

## 12. Ghi chú bổ sung sau khi freeze

(Không sửa bất cứ mục nào ở trên. Mọi phát hiện giữa chừng ghi vào đây,
kèm ngày, và phân tích thêm phải đánh dấu EXPLORATORY.)

- 
