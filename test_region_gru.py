# Kiem tra RegionBiGRU. Khong can du lieu that, khong can GPU, chay vai giay.
#
# Phep kiem 2 va 3 cua plan.md muc 10.
#
# Hai dieu can chung minh:
#   (1) Duong du phong cua eval (antigen.py:1027, mot Data don, covered_indices
#       phang) cho ra KET QUA Y HET duong chay theo batch. Neu lech, hai duong
#       cham diem tren hai thu khac nhau ma khong bao loi.
#   (2) Nhanh nay PHU THUOC thu tu node. Day la ly do thu tu node bat buoc phai
#       la thu tu chuoi. Neu mot ngay nao do covered_indices khong con tang dan,
#       ket qua se sai lang le -- nen phai co assert chan lai.

import torch
from bce.model.RoBep import RegionBiGRU

torch.manual_seed(0)
IN = 8
gru = RegionBiGRU(IN, hidden=4, gap_dim=3).eval()
OUT = gru.out_dim          # = 2 * hidden = 8
ok = 0


def pas(msg):
    global ok
    ok += 1
    print(f"  [{ok}] {msg}")


# ---------------------------------------------------------------- 1. batch path
h = torch.randn(7, IN)
batch = torch.tensor([0, 0, 0, 0, 1, 1, 1])
ci = [[10, 11, 12, 13], [50, 51, 52]]
with torch.no_grad():
    out = gru(h, batch, ci)
assert out.shape == (7, OUT), out.shape
pas(f"duong batch: 2 vung (4+3 node) -> {tuple(out.shape)}")


# ------------------------------------------- 2. duong du phong == duong batch
# Day la phep kiem quan trong nhat trong file. Chay TUNG vung mot nhu
# antigen.py:1027-1029 lam, roi so voi dung nhung dong tuong ung cua ket qua
# batch o tren. Dat duoc dieu nay nghia la ba thu cung dung mot luc:
#   - ham forward nhan ca covered_indices phang va batch=None
#   - out[mask] tra ve dung thu tu node ban dau
#   - phan padding cua vung ngan khong ro ri sang vung dai
row = 0
worst = 0.0
for r, idx_list in enumerate(ci):
    n = len(idx_list)
    with torch.no_grad():
        alone = gru(h[row:row + n], None, list(idx_list))   # list phang, batch=None
    d = (out[row:row + n] - alone).abs().max().item()
    worst = max(worst, d)
    row += n
assert row == h.size(0)
# Nguong 1e-4: GRU chay voi batch 2 va batch 1 dung GEMM kich thuoc khac nhau
# nen co the lech vai bit cuoi cua float32. Lech thuc te in ra ben duoi --
# neu no co 1e-7 thi la trung khop, neu no co 1e-5 thi la nhieu so thuc.
assert worst < 1e-4, f"duong du phong LECH duong batch: {worst:.3e}"
pas(f"duong du phong khop duong batch, lech lon nhat = {worst:.3e}")


# ------------------------------------------------- 3. gap thuc su di vao model
# Cung h, cung do thi, chi khac khoang cach giua cac residue trong chuoi.
# Ket qua PHAI khac nhau, neu khong thi gap_enc khong duoc noi vao.
h0 = torch.randn(5, IN)
b0 = torch.zeros(5, dtype=torch.long)
with torch.no_grad():
    a_tight = gru(h0, b0, [[10, 11, 12, 13, 14]])   # lien tiep, gap = 1
    a_loose = gru(h0, b0, [[10, 20, 30, 40, 50]])   # cach 10, gap = 10
d = (a_tight - a_loose).abs().max().item()
assert d > 1e-4, f"doi khoang cach residue ma ket qua khong doi ({d:.3e}): gap_enc chet"
pas(f"gap doi -> ket qua doi, lech = {d:.3e}")


# ------------------------------------------------- 4. phu thuoc thu tu node
# Dao thu tu cac dong cua h, giu covered_indices tang dan.
# Mot module tinh theo TUNG node (nhu node_classifier cua baseline) se cho
# ket qua chi bi dao theo, tuc c == a[perm]. BiGRU thi khong.
perm = torch.tensor([2, 0, 4, 1, 3])
with torch.no_grad():
    c = gru(h0[perm], b0, [[10, 11, 12, 13, 14]])
d = (a_tight[perm] - c).abs().max().item()
assert d > 1e-4, (
    f"dao thu tu node ma ket qua chi bi dao theo ({d:.3e}): "
    "GRU khong doc chuoi, nhanh nay vo nghia"
)
pas(f"dao thu tu node -> ket qua KHAC (khong chi bi dao theo), lech = {d:.3e}")


# -------------------------------------------- 5. assert chan covered_indices xau
# Neu mot ngay nao do thu tu node khong con la thu tu chuoi, phai bao loi,
# khong duoc tinh ra mot con so trong hop ly.
try:
    gru(h0, b0, [[14, 13, 12, 11, 10]])          # giam dan
except AssertionError as e:
    pas(f"ci giam dan -> bao loi dung: {str(e)[:48]}")
else:
    raise SystemExit("LOI: ci giam dan ma khong bao loi gi")

try:
    gru(h0, b0, [[10, 11, 12]])                  # 3 chi so cho 5 node
except AssertionError as e:
    pas(f"so node lech -> bao loi dung: {str(e)[:48]}")
else:
    raise SystemExit("LOI: so node lech ma khong bao loi gi")


# ------------------------------------------------- 6. vung chi co 1 residue
# plan.md muc 10 phep kiem 3. Nho nhat quan sat duoc trong du lieu la 11,
# nhung pack_padded_sequence voi do dai 1 khong duoc phep vo.
with torch.no_grad():
    one = gru(torch.randn(1, IN), None, [42])
assert one.shape == (1, OUT), one.shape
pas(f"vung 1 residue chay rieng -> {tuple(one.shape)}")

# Va 1 residue nam canh mot vung dai, trong cung batch (co padding).
h1 = torch.randn(5, IN)
with torch.no_grad():
    mixed = gru(h1, torch.tensor([0, 0, 0, 0, 1]), [[10, 11, 12, 13], [99]])
    tail = gru(h1[4:5], None, [99])
assert mixed.shape == (5, OUT), mixed.shape
d = (mixed[4:5] - tail).abs().max().item()
assert d < 1e-4, f"vung 1 residue bi padding cua vung dai lam sai: {d:.3e}"
pas(f"vung 1 residue nam canh vung 4 residue, lech = {d:.3e}")


print(f"\n{ok}/8 phep kiem qua. RegionBiGRU dung nhu thiet ke.")
