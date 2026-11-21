# Ap 2 ban va ma nguon vao repo, dung Y NGUYEN logic cua ham patch() trong
# o setup Kaggle -- logic do da chay dung tren Kaggle, viet lai kieu khac chi
# them rui ro.
#
# Muc dich: dua repo tren may giong het code dang chay tren Kaggle, de sau khi
# push len fork thi MOT SHA duy nhat quyet dinh toan bo code, khong con phep
# thay chuoi nao chay luc mo notebook.
#
# Chay:  python apply_patches.py
# Chay lan hai: in "da va tu truoc, bo qua", khong loi.
#
# Chu y: chi ap 2 ban va. plan.md muc 8 liet ke 4, nhung 2 cai dau
# (loading.py csv_name, data_preparation.py token/override) da dung san o
# upstream -- xem muc 12 ngay 2026-11-21.

import hashlib
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))


def patch(path, old, new, ten):
    """Logic khop/thay y nguyen ham patch() trong o setup Kaggle.

    Khac mot diem, co y: newline="" ca khi doc va khi ghi, de giu nguyen kieu
    xuong dong goc cua file. Ban tren Kaggle dung open(path).read() -- tren
    Linux file la LF nen khong anh huong gi, nhung tren Windows voi
    core.autocrlf=true thi file trong thu muc lam viec la CRLF, va doc kieu
    do se bien ca file thanh LF, lam git diff trong nhu sua ca nghin dong.
    """
    s = open(path, encoding="utf-8", newline="").read()
    if old in s:
        assert s.count(old) == 1, f"{ten}: tim thay {s.count(old)} cho thay vi 1 - DUNG LAI"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(s.replace(old, new))
        print(f"da va {ten}")
        return "va moi"
    elif new in s:
        print(f"{ten}: da va tu truoc, bo qua")
        return "da co"
    else:
        raise SystemExit(f"{ten}: KHONG tim thay doan can va - DUNG LAI")


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


targets = [
    (
        f"{REPO}/src/bce/data/data.py",
        "np.zeros((data.num_nodes, 1280), dtype=np.float32)",
        "np.zeros((data.num_nodes, 1), dtype=np.float32)",
        "data.py zeros 1280->1",
    ),
    (
        f"{REPO}/src/bce/utils/trainer.py",
        "k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]",
        "k_values = list(self.args.k_list)",
        "trainer.py k_list",
    ),
]

for path, _, _, ten in targets:
    if not os.path.exists(path):
        raise SystemExit(f"{ten}: khong thay file {path} - DUNG LAI")

print(f"repo: {REPO}\n")
states = [patch(*t) for t in targets]

# Doc lai tu dia, khong tin lenh ghi
print()
for path, old, new, ten in targets:
    s = open(path, encoding="utf-8", newline="").read()
    assert new in s, f"{ten}: doc lai khong thay doan moi - DUNG LAI"
    assert old not in s, f"{ten}: doc lai VAN thay doan cu - DUNG LAI"
    print(f"  {ten:26s} sha256={sha(path)}")

print(f"\n2/2 ban va da co trong repo ({', '.join(states)}).")
print("Buoc sau: chay lai check_dims.py va 2 file test, roi commit.")
