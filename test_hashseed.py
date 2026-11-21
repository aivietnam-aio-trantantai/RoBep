# Chung minh lat cat val cua RoBep khong tai lap duoc khi thieu PYTHONHASHSEED.
#
# Phep kiem 1 cua plan.md muc 10, phan co che.
#
# File nay tai lap Y NGUYEN logic chia val cua src/bce/data/data.py:1243-1264,
# nhung chay tren khoa protein GIA, nen khong can du lieu that, khong can torch,
# chay trong vai giay.
#
# Cach chay:  python test_hashseed.py
#
# Ghi chu quan trong: file nay tu goi lai chinh no bang subprocess, va KHONG
# dung co -I hay -E, vi hai co do lam python BO QUA bien moi truong
# PYTHONHASHSEED -- dung chung se lam test mat tac dung ma van bao qua.

import hashlib
import json
import os
import random
import subprocess
import sys

N_PROT = 250        # bang so protein train that sau sai lech S2
SEED = 0            # seed dau tien trong plan.md muc 6
N_RUN = 5


def fake_keys():
    """250 khoa dang <pdb>_<chain>, sinh co dinh, khong co yeu to ngau nhien."""
    return [f"{1000 + i:04d}_A" for i in range(N_PROT)]


def split_once(keys, seed):
    """Ban sao cua data.py:1243-1264. Tra ve danh sach protein thuoc val."""
    protein_keys = set()                        # data.py:1243
    for k in keys:
        protein_keys.add(k)                     # data.py:1248

    protein_keys_list = list(protein_keys)      # data.py:1254  <-- cho hong
    total = len(protein_keys_list)
    cut = int(0.8 * total)                      # data.py:1256

    random.seed(seed)                           # data.py:1260
    random.shuffle(protein_keys_list)           # data.py:1261

    val_proteins = protein_keys_list[cut:]      # data.py:1264
    return sorted(val_proteins)


def digest(val):
    return hashlib.sha256("|".join(val).encode()).hexdigest()[:12]


# ----------------------------------------------------------------- che do con
if len(sys.argv) > 1 and sys.argv[1] == "child":
    val = split_once(fake_keys(), SEED)
    print(json.dumps({
        "hash": digest(val),
        "n_val": len(val),
        "dau3": val[:3],
        "pyhashseed": os.environ.get("PYTHONHASHSEED", "(khong dat)"),
    }))
    sys.stdout.flush()
    sys.exit(0)


# ----------------------------------------------------------------- che do cha
def run_children(pyhashseed):
    env = dict(os.environ)
    env.pop("PYTHONHASHSEED", None)
    if pyhashseed is not None:
        env["PYTHONHASHSEED"] = pyhashseed
    out = []
    for _ in range(N_RUN):
        r = subprocess.run([sys.executable, __file__, "child"],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise SystemExit(f"process con loi:\n{r.stderr}")
        out.append(json.loads(r.stdout))
    return out


# Phien ban python PHAI in ra. Lat cat val phu thuoc phien ban phu cua python,
# khong chi phu thuoc PYTHONHASHSEED: do duoc hash('1000_A') voi
# PYTHONHASHSEED=0 la -8441845281083349708 tren 3.10.22 va
# -7910106771320278984 tren 3.13. Thieu dong nay thi hai lan chay o hai moi
# truong conda khac nhau se cho hai hash khac nhau ma khong hieu tai sao.
print(f"python {sys.version.split()[0]}   hash('1000_A') voi seed=0: ", end="")
_h = subprocess.run([sys.executable, "-c", "print(hash('1000_A'))"],
                    capture_output=True, text=True,
                    env={**os.environ, "PYTHONHASHSEED": "0"}).stdout.strip()
print(_h)
print(f"Chia {N_PROT} protein thanh 8:2 voi seed={SEED}, {N_RUN} process moi truong hop.\n")

print("A. KHONG dat PYTHONHASHSEED (giong khi chay 'python main.py' tran)")
a = run_children(None)
for r in a:
    print(f"     val = {r['n_val']} protein  hash={r['hash']}  dau3={r['dau3']}")
ha = {r["hash"] for r in a}
print(f"   -> {len(ha)} lat cat KHAC NHAU tren {N_RUN} lan chay\n")

print("B. PYTHONHASHSEED=0 (giong lenh trong plan.md muc 7)")
b = run_children("0")
for r in b:
    print(f"     val = {r['n_val']} protein  hash={r['hash']}  dau3={r['dau3']}")
hb = {r["hash"] for r in b}
print(f"   -> {len(hb)} lat cat khac nhau tren {N_RUN} lan chay\n")

assert len(hb) == 1, (
    f"PYTHONHASHSEED=0 ma van ra {len(hb)} lat cat khac nhau. "
    "Vay con mot nguon bat dinh khac, PHAI tim ra truoc khi chay thi nghiem."
)
print(f"   PYTHONHASHSEED=0: lat cat on dinh, hash = {hb.pop()}")

if len(ha) == 1:
    print("\nCANH BAO: truong hop A cung chi ra 1 lat cat.")
    print("Test nay mat tac dung -- co the moi truong da dat san PYTHONHASHSEED,")
    print("hoac phien ban python nay khong gieo ngau nhien ham bam chuoi.")
    print("Kiem tra bang:  python -c \"import os;print(os.environ.get('PYTHONHASHSEED'))\"")
    sys.exit(1)

print(f"\nKET LUAN: thieu PYTHONHASHSEED thi lat cat val doi theo tung process")
print(f"({len(ha)}/{N_RUN} lat cat khac nhau), du seed khong doi.")
print("Moi lenh train PHAI co PYTHONHASHSEED=0, neu khong hai nhanh")
print("train tren hai tap du lieu khac nhau ma khong bao loi gi.")
