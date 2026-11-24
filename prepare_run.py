#!/usr/bin/env python3
"""Chuan bi mot lan chay RoBep: kiem code, cat tap train, quan ly cache, ghi env.json.

Chuyen tu O 1 cua notebook Kaggle sang script trong repo, de MOT SHA quyet dinh
toan bo code (muc dich ghi o dau apply_patches.py). Logic cat tap con, cach bam
va cac phep kiem duoc giu NGUYEN VAN. Nhung cho khac voi O 1 duoc danh dau [DOI].

Chay:
    python prepare_run.py --src <thu muc du lieu goc> --work <thu muc lam viec> \
                          --n-train 250

Thoat ma 0 = sach. Ma khac 0 = co van de, DUNG LAI.
"""

import argparse
import hashlib
import glob
import json
import os
import shutil
import subprocess
import sys
import time

# [DOI] O 1 ghi EXPECT_PY = "3.13.16" va assert bang. Do duoc ngay 2026-11-24:
# 3.13.14 tren may 24gb cho split_fp = 718d6edf9aee, trung voi 3.13.16 tren
# Kaggle. Nen day la DANH SACH phien ban da co bang chung, khong phai xoa assert.
EXPECT_PY = ("3.13.14", "3.13.16")

EXPECT_TRAIN_HASH = "82a241897ca0"   # tai N_TRAIN = 250
EXPECT_SPLIT_FP   = "718d6edf9aee"   # tai N_TRAIN = 250, seed 0

CODE = ["src/bce/model/RoBep.py", "src/bce/data/data.py",
        "src/bce/utils/trainer.py", "main.py"]

NEEDLES = [
    ("src/bce/data/data.py",     "np.zeros((data.num_nodes, 1), dtype=np.float32)", "data.py zeros 1280->1"),
    ("src/bce/utils/trainer.py", "k_values = list(self.args.k_list)",               "trainer.py k_list"),
    ("src/bce/model/RoBep.py",   "class RegionBiGRU",                               "lop RegionBiGRU"),
    ("main.py",                  "--use_region_gru",                                "co --use_region_gru"),
]


def nfiles(p):
    return 1 if os.path.isfile(p) else sum(len(f) for _, _, f in os.walk(p))


def check_cache(data_dir):
    """Xoa file cache ghi do. num_samples duoc ghi NGAY khi mo file, truoc moi
       graph, nen phai kiem graph CUOI CUNG chu khong chi kiem num_samples."""
    try:
        import h5py
    except ImportError:
        print("  chua co h5py, bo qua kiem cache")
        return
    files = sorted(glob.glob(f"{data_dir}/region_cache/**/*.h5", recursive=True))
    if not files:
        print("  chua co file cache nao")
        return
    for f_ in files:
        try:
            with h5py.File(f_, "r") as hf:
                n = int(hf.attrs["num_samples"])
                assert n > 0, "num_samples = 0"
                last = f"graph_{n-1}/covered_indices"
                assert last in hf, f"thieu {last} -> file ghi do"
            print(f"  cache OK  : {os.path.basename(f_)}  ({n} mau)")
        except Exception as e:
            os.remove(f_)
            print(f"  cache HONG -> da xoa: {os.path.basename(f_)}  ({type(e).__name__}: {e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src",     required=True, help="thu muc du lieu GOC, chi doc")
    ap.add_argument("--work",    required=True, help="thu muc lam viec, se bi ghi")
    ap.add_argument("--repo",    default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--commit",  default="aa0689ab3b9d2d301128718ce5aaaeb44ee78cf3")
    ap.add_argument("--env-out", default=None, help="noi ghi env.json")
    a = ap.parse_args()

    src, work, repo, n_train = a.src, a.work, a.repo, a.n_train
    t0 = time.time()

    # --- 0. [DOI] src va work PHAI khac nhau. O 1 tren Kaggle luon khac vi src
    #        la /kaggle/input chi doc. Tren may thuong hai cai co the trung, va
    #        khi do script se ghi de danh sach train goc -> hong im lang.
    if os.path.realpath(src) == os.path.realpath(work):
        raise SystemExit("--src va --work KHONG duoc tru cung mot cho - DUNG LAI")
    if os.path.realpath(work).startswith(os.path.realpath(src) + os.sep):
        raise SystemExit("--work nam trong --src - DUNG LAI")

    # --- 1. kho ma. [DOI] O 1 doi HEAD == commit da ghim. Khong dung duoc nua:
    #        nhanh bigru-experiment nhan them cac commit chi THEM file duoi
    #        results/ (quy uoc ghi ket qua), nen HEAD khac ma CODE van y nguyen.
    #        Thu that su can bao dam la ma nguon khong doi, nen kiem thang dieu do.
    #        Chat hon: no bat ca truong hop HEAD trung ma file bi sua trong cay.
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    known = subprocess.run(["git", "-C", repo, "cat-file", "-e", a.commit + "^{commit}"],
                           capture_output=True)
    assert known.returncode == 0, f"repo khong co commit {a.commit[:12]} - DUNG LAI"
    code_diff = subprocess.run(
        ["git", "-C", repo, "diff", "--name-only", a.commit, "HEAD", "--"] + CODE,
        capture_output=True, text=True, check=True).stdout.split()
    assert not code_diff, \
        f"ma nguon lech so voi {a.commit[:12]}: {code_diff} - DUNG LAI"
    print(f"HEAD {head[:12]} | ma nguon khop commit da ghim {a.commit[:12]} OK")

    # --- 2. KIEM code, khong va
    for path, needle, ten in NEEDLES:
        assert needle in open(f"{repo}/{path}").read(), \
            f"{ten}: KHONG thay trong {path} - DUNG LAI"
        print(f"  code OK   : {ten}")

    # --- 2b. khong ai duoc sua 4 file code. Chi liet ke dung 4 file nay, khong
    #         dung "-- src", vi egg-info va .pyc bi upstream commit vao repo va
    #         chung bi sinh lai moi lan pip install -e hay import bce.
    dirty = subprocess.run(["git", "-C", repo, "diff", "--name-only", "--"] + CODE,
                           capture_output=True, text=True).stdout.split()
    assert not dirty, f"4 file code bi sua sau khi clone: {dirty} - DUNG LAI"

    # --- 3. [DOI] O 1 cai goi bang pip. Tren may moi truong da dung san va da
    #        duoc kiem (torch 2.11.0+cu130, cuda True). Cai lai co the doi phien
    #        ban -> pha moi truong da do. Nen chi KIEM import duoc hay khong.
    import torch
    import torch_geometric  # noqa: F401
    import bce              # noqa: F401
    assert torch.cuda.is_available(), "torch khong thay GPU - DUNG LAI"

    # --- 4. du lieu. epitopes LUON chep de khong dung nham ban cua repo
    os.makedirs(work, exist_ok=True)
    for item in sorted(os.listdir(src)):
        s_, d_ = f"{src}/{item}", f"{work}/{item}"
        if item.endswith(".zip") or item.endswith(".goc"):
            continue                                   # [DOI] bo qua file phu
        if item != "epitopes" and os.path.exists(d_) and nfiles(d_) == nfiles(s_):
            continue
        if os.path.isdir(s_):
            shutil.rmtree(d_, ignore_errors=True)
            shutil.copytree(s_, d_)
        else:
            shutil.copy2(s_, d_)

    # --- 4a. [DOI] ban GOC phai con nguyen 574. Neu no da bi cat tu lan truoc
    #         thi moi thu sau day sai ma khong bao loi.
    src_splits = json.load(open(f"{src}/epitopes/data_splits.json"))
    assert len(src_splits["train"]) == 574, (
        f"ban GOC co {len(src_splits['train'])} train, phai 574. "
        "Co ve da bi ghi de - DUNG LAI, khoi phuc tu ban sao")

    # --- 4b. cat bot tap train (plan.md muc 7, sai lech S2). Tap test giu nguyen.
    p = f"{work}/epitopes/data_splits.json"
    os.chmod(p, 0o644)                                 # [DOI] ban chep co the thua ke quyen chi doc
    with open(p) as fh:
        d = json.load(fh)
    full = sorted(tuple(x) for x in d["train"])
    if len(full) > n_train:
        import random
        random.Random(12345).shuffle(full)
        d["train"] = [list(x) for x in sorted(full[:n_train])]
        with open(p, "w") as fh:
            json.dump(d, fh)

    with open(p) as fh:
        chk = json.load(fh)                            # doc lai, khong tin lenh ghi
    assert len(chk["train"]) == n_train, \
        f"train = {len(chk['train'])}, phai {n_train} - DUNG LAI"
    h = hashlib.sha256(json.dumps(chk["train"]).encode()).hexdigest()[:12]
    print(f"train: {len(full)} -> {len(chk['train'])} | test giu nguyen: {len(chk['test'])}")
    print(f"sha256 danh sach train: {h}")

    # --- 4a2. [DOI] MOI antigen trong tap train phai co du file. Khong co trong
    #          O 1. Do duoc 2026-11-24: 3u4e_J nam trong danh sach train nhung
    #          thieu ca antigen_sphere, rsa lan pdb. No o vi tri 428 sau khi xao,
    #          nen N >= 429 se keo no vao.
    def stems(sub, ext):
        return {f[:-len(ext)] for f in os.listdir(f"{work}/{sub}") if f.endswith(ext)}
    sphere, rsa = stems("antigen_sphere", ".h5"), stems("rsa", ".npy")
    pdb = stems("pdb", ".pdb")
    keys = {f"{x[0]}_{x[1]}" for x in chk["train"]}
    ids  = {x[0] for x in chk["train"]}
    thieu = {"antigen_sphere": sorted(keys - sphere),
             "rsa":            sorted(keys - rsa),
             "pdb":            sorted(ids - pdb)}
    if any(thieu.values()):
        for k, v in thieu.items():
            if v:
                print(f"  THIEU trong {k}: {v}")
        raise SystemExit(f"N_TRAIN = {n_train} keo vao antigen khong co du file - DUNG LAI")
    print(f"  du file   : {len(keys)} antigen train deu co sphere, rsa, pdb")

    # --- 4c. ten file cache KHONG chua danh sach train -> tu xoa khi danh sach doi
    cache, stamp = f"{work}/region_cache", f"{work}/region_cache/.train_hash"
    old_h = open(stamp).read().strip() if os.path.exists(stamp) else None
    if old_h != h:
        if os.path.exists(cache):
            shutil.rmtree(cache, ignore_errors=True)
            print("danh sach train da doi -> xoa region_cache cu")
        os.makedirs(cache, exist_ok=True)
        with open(stamp, "w") as fh:
            fh.write(h)

    # --- 4d. cache ghi do khong bao loi khi nap -> kiem trong file
    check_cache(work)

    # --- 4e. dau van tay lat cat train/val. Phai tinh trong tien trinh CON voi
    #         PYTHONHASHSEED=0, vi hash randomization bi chot luc interpreter khoi dong.
    _code = ("import json,random,hashlib,sys;"
             "k=[f'{a}_{b}' for a,b in json.load(open(sys.argv[1]))['train']];"
             "l=list(set(k));random.seed(0);random.shuffle(l);"
             "print(hashlib.sha256('|'.join(sorted(l[int(0.8*len(l)):])).encode()).hexdigest()[:12])")
    split_fp = subprocess.run([sys.executable, "-c", _code, p], capture_output=True,
                              text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": "0"}).stdout.strip()
    py_ver = sys.version.split()[0]

    print()
    assert py_ver in EXPECT_PY, \
        f"python {py_ver}, phai thuoc {EXPECT_PY} - lat cat val SE KHAC - DUNG LAI"
    print(f"  python     {py_ver}  KHOP")

    # [DOI] hai gia tri tham chieu chi dung tai N_TRAIN = 250. O N khac chung
    # PHAI khac, nen chi so sanh khi n_train == 250, va in ra de ghi vao muc 12.
    if n_train == 250:
        assert h == EXPECT_TRAIN_HASH, \
            f"train_hash {h}, phai {EXPECT_TRAIN_HASH} - DUNG LAI"
        assert split_fp == EXPECT_SPLIT_FP, \
            f"split_fp {split_fp}, phai {EXPECT_SPLIT_FP} - DUNG LAI"
        print(f"  split_fp   {split_fp}  KHOP")
    else:
        print(f"  split_fp   {split_fp}   <- N={n_train}, ghi gia tri nay vao plan.md muc 12")

    # --- 5. ghi lai moi truong (plan.md muc 7)
    import importlib.metadata as md
    env = {"commit": head, "code_commit": a.commit, "repo": repo,
           "python": py_ver, "split_fp": split_fp,
           "train_hash": h,
           "n_train": len(chk["train"]), "n_test": len(chk["test"]),
           "torch": torch.__version__, "cuda": torch.cuda.is_available(),
           "gpu": torch.cuda.get_device_name(0),
           "torch_geometric": md.version("torch_geometric"), "esm": md.version("esm"),
           "cpu_count": os.cpu_count()}
    print()
    for k, v in env.items():
        print(f"  {k:16s} {v}")
    out = a.env_out or f"{work}/env.json"
    with open(out, "w") as fh:
        json.dump(env, fh, indent=2)
    print(f"\nda ghi {out}   ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
