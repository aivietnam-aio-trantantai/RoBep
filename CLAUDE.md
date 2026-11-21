# Quy tắc dự án — so sánh RoBep gốc và RoBep + RegionBiGRU

## Bằng chứng

- Mọi con số bạn báo cáo phải đến từ một run đã được ghi trong `runs.jsonl`.
  Nếu một con số không chỉ ra được dòng log tương ứng thì không được báo cáo.
- Không trích dẫn paper nào mà bạn chưa mở trong phiên làm việc này.
- Tách riêng phần ĐO ĐƯỢC và phần SUY LUẬN trong mọi báo cáo.

## Repo này: chỉ tin code, không tin comment

Repo RoBep có ít nhất 5 chỗ tài liệu lệch với code:
- comment `"Save best F1 model"` nhưng code lưu theo MCC (`trainer.py:285`)
- help của `--val` ghi "combine train+val" nhưng code lấy test làm val
  (`trainer.py:127-129`)
- banner và thông báo ghi `k=[1..7]` nhưng code duyệt `[1..14]`
  (`main.py:166`, `trainer.py:786`, `trainer.py:803`)
- type hint `-> pd.DataFrame` nhưng hàm trả về tuple (`loading.py:20`)
- comment `# Set random seed for reproducible split` (`data.py:1258`)
  nhưng lát cắt KHÔNG tái lập được: `data.py:1254` đọc thứ tự ra từ một
  `set` chuỗi trước khi shuffle, và thứ tự đó đổi theo từng tiến trình.
  Đo được: không có `PYTHONHASHSEED` thì 5/5 tiến trình cùng seed cho 5
  tập val khác nhau (`test_hashseed.py`, 2026-11-21).

Vì vậy: khi được hỏi code làm gì, hãy đọc code và trích `file:dòng`.
Không trả lời dựa trên comment, help text, hay tên biến.
Nếu không chắc, nói rõ là không chắc. Không đoán.

## Thí nghiệm

- Không bắt đầu một run nào khi `plan.md` chưa ở trạng thái FROZEN và tôi
  chưa duyệt.
- Mọi lệnh train phải đúng dạng trong `plan.md` mục 7:
  `--val --k_list 7 --radii 18`, chạy với `PYTHONHASHSEED=0` và
  `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`. Thiếu bất cứ phần nào thì run
  đó không dùng được.
- **`PYTHONHASHSEED=0` không phải tùy chọn.** Thiếu nó, lát cắt train/val
  đổi theo từng tiến trình dù cùng seed (`data.py:1254`, đo được 5/5 tiến
  trình cho 5 tập val khác nhau). Hai nhánh sẽ train trên hai tập dữ liệu
  khác nhau và không có dòng log nào báo. Run thiếu biến này phải bỏ, dù
  đã chạy xong.
- **Và `PYTHONHASHSEED=0` một mình chưa đủ.** Lát cắt còn phụ thuộc phiên
  bản phụ của Python: đo được `hash('1000_A')` với `PYTHONHASHSEED=0` là
  `-8441845281083349708` trên Python 3.10.22 và `-7910106771320278984`
  trên Python 3.13. Nên mọi run phải chạy trên cùng một phiên bản phụ
  Python. Môi trường Kaggle phải được ghim ("pin to original
  environment"), và phiên bản Python phải ghi vào `env.json` mỗi phiên.
- Không bao giờ chạy train thiếu `--val`: thiếu nó thì test set bị dùng
  làm val (`trainer.py:127-129`).
- `--k_list 7` chỉ có tác dụng khi bản vá 3 đã được áp dụng
  (`trainer.py:803`). Kiểm tra bản vá trước mỗi lần chạy.
- Tập test chỉ dùng ở bước báo cáo cuối cùng. Không dùng test để chọn
  checkpoint, chọn epoch, chọn k, hay chọn ngưỡng.
- Không dùng `--split val` ở chế độ eval: `loading.py:137-142` nuốt mất
  `KeyError` và trả về toàn bộ antigen gồm cả train, mà không báo lỗi.
- Báo cáo mọi seed đã lên kế hoạch, kể cả seed cho kết quả xấu.
- Mọi bản vá phải áp dụng y hệt cho cả hai nhánh, và ghi vào `plan.md` mục 8.

## Bảy phép kiểm bắt buộc trước mỗi lần train

Repo này có nhiều chỗ hỏng mà không báo lỗi, nên bảy phép kiểm này không
được bỏ qua:

1. `len(dataset) > 0`. `data.py:681-684` nuốt ngoại lệ khi đọc cache và
   trả về `data_list = []`. Train trên dataset rỗng vẫn chạy và vẫn in ra
   một con số trông hợp lý.
2. `sha256` của danh sách train phải khớp giữa mọi run của cả hai nhánh.
   Nó được in ra ở ô setup. Khác nhau nghĩa là hai nhánh dùng dữ liệu
   khác nhau, mọi so sánh đều vô nghĩa.
3. `region_cache` phải khớp với danh sách train đang dùng. Tên file cache
   không chứa danh sách train, nên cache cũ vẫn được nạp sau khi đổi
   danh sách. Ô setup giữ một file dấu `.train_hash` để chặn việc này —
   không được bỏ cơ chế đó.
4. **Run phải NẠP cache, không được tự dựng** (plan.md mục 7, sai lệch
   S3). Đường dựng bỏ qua lọc `zero_ratio`, đường nạp thì không, nên hai
   đường cho hai tập dữ liệu khác nhau mà không báo gì. Dấu hiệu nhận
   biết trong log: `Data loading time` khoảng 219 giây là nạp, khoảng
   1921 giây là đang dựng — thấy con số lớn thì DỪNG run đó lại.
5. `torch.get_num_threads()` phải bằng **2**. Ô đo in ra con số này
   trước khi chạy. Khác đi nghĩa là điều kiện chạy đã đổi.
6. **Số tham số trong log phải khớp với nhánh đang chạy.** Dòng
   `RoBep total params:` phải in ra:
   - nhánh gốc: `4,758,039`
   - nhánh BiGRU: `5,725,239`

   Nhánh BiGRU mà in ra `4,758,039` nghĩa là cờ `--use_region_gru`
   không ăn, và bạn đang train baseline trong khi tưởng là đang train
   BiGRU. Đây là chỗ hỏng im lặng nhất của repo: `get_model`
   (`RoBep.py:529-532`) lấy giá trị mặc định cho mọi tham số không có
   trong argparse và không cảnh báo, nên gõ sai tên cờ không gây lỗi
   nào. Hai con số trên đo bằng `check_dims.py` ngày 2026-11-21, và
   `4,758,039` khớp đúng với log run đo trên Kaggle — nên chúng cũng
   là phép kiểm "code trên máy == code trên Kaggle".
7. **Phiên bản Python và dấu vân tay lát cắt val phải khớp** với giá trị
   ghi trong `env.json` của phiên đầu tiên. Lát cắt train/val phụ thuộc
   phiên bản phụ của Python (xem phần Thí nghiệm ở trên), và Kaggle nâng
   image theo thời gian. 30 run trải qua nhiều phiên cách nhau nhiều
   ngày, nên đây là chỗ dễ hỏng im lặng nhất của cả thí nghiệm: Python
   đổi thì hai nhóm run trước và sau không so sánh được, mà không có dòng
   log nào báo.

## Metric

- Metric chính là AUPRC từ `evaluate_model`. Chỉ metric này dùng để kết luận.
- Checkpoint dùng để báo cáo là `best_auprc_model.bin`, không phải
  `best_mcc_model.bin`.
- Không báo cáo các metric nhị phân ở chế độ PROBABILITY như bằng chứng:
  ngưỡng của chúng bị tối ưu trên chính split đang chấm (`results.py:153`).

## Báo cáo

- Áp dụng đúng decision rule trong `plan.md` mục 4. Không đổi tiêu chí.
- Nếu kết quả là inconclusive, ghi đúng là inconclusive.
- Không chạy thêm seed ngoài số đã định trong `plan.md` mục 6.
- Khi phát hiện vấn đề giữa chừng: ghi vào `plan.md` mục 12 kèm ngày.
  Không sửa các mục 1-11.
