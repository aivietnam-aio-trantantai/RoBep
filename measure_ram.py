#!/usr/bin/env python3
"""Do RAM dinh va VRAM dinh cua mot lan chay train, roi dung som.

Dung de chot N (plan.md muc 7 sai lech S2). Khong phai mot lan chay that:
no dung ngay sau epoch 1 nen KHONG duoc ghi ket qua vao runs.jsonl.

Canh RAM theo dung cach cua O 2 notebook Kaggle: doc /proc/meminfo moi giay,
lay MemTotal - MemAvailable. VRAM lay bang nvidia-smi va CHI tinh tien trinh con.

Chay:
    python measure_ram.py --work <thu muc lam viec> --n-train 420
"""

import argparse
import datetime
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

peak = {"ram": 0.0, "proc": 0.0, "vram": 0}
proc = {"pid": None}
stop = False
MEM_KIND = {"name": None}


def _mem_kb(pid):
    """Bo nho cua MOT tien trinh, theo KB.

    Uu tien Pss trong smaps_rollup: trang nho dung chung duoc chia deu cho cac
    tien trinh dung no, nen cong lai KHONG bi dem trung. Dataloader fork ra
    nhieu worker dung chung trang, lay VmRSS roi cong se phong dai rat nhieu.
    Khong doc duoc smaps_rollup thi lui ve VmRSS (chan tren, khong phai so that).
    """
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for ln in fh:
                if ln.startswith("Pss:"):
                    MEM_KIND["name"] = MEM_KIND["name"] or "Pss"
                    return int(ln.split()[1])
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    MEM_KIND["name"] = MEM_KIND["name"] or "VmRSS (chan tren)"
                    return int(ln.split()[1])
    except Exception:
        pass
    return 0


def proc_tree_gib(root):
    """Tong bo nho cua root va moi tien trinh con chau, theo GiB."""
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as fh:
                parts = fh.read().rsplit(")", 1)[1].split()
            kids.setdefault(int(parts[1]), []).append(int(d))
        except Exception:
            continue
    tot, stack, seen = 0, [root], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        tot += _mem_kb(p)
        stack.extend(kids.get(p, []))
    return tot / 2**20


def gpu_mem():
    """Chi lay VRAM cua tien trinh con. Tien trinh cha co the cung giu mot
       CUDA context, khong duoc tinh vao."""
    pid = proc["pid"]
    if pid is None:
        return 0
    try:
        o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout
        for ln in o.strip().splitlines():
            a = [x.strip() for x in ln.split(",")]
            if len(a) == 2 and a[0].isdigit() and int(a[0]) == pid:
                return int(a[1])
    except Exception:
        pass
    return 0


def watch():
    i = 0
    while not stop:
        try:
            with open("/proc/meminfo") as fh:
                d = {l.split(":")[0]: int(l.split()[1]) for l in fh}
            peak["ram"] = max(peak["ram"], (d["MemTotal"] - d["MemAvailable"]) / 2**20)
        except Exception:
            pass
        if proc["pid"] is not None:
            try:
                peak["proc"] = max(peak["proc"], proc_tree_gib(proc["pid"]))
            except Exception:
                pass
        if i % 5 == 0:                      # nvidia-smi cham hon, 5s mot lan
            peak["vram"] = max(peak["vram"], gpu_mem())
        i += 1
        time.sleep(1)                       # RAM: 1s de khong bo sot dinh ngan


def main():
    global stop
    ap = argparse.ArgumentParser()
    ap.add_argument("--work",    required=True)
    ap.add_argument("--repo",    default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--n-train", type=int, required=True, help="chi de ghi nhan, khong truyen vao main.py")
    ap.add_argument("--seed",    type=int, default=0)
    ap.add_argument("--log",     default=None)
    ap.add_argument("--use-region-gru", action="store_true")
    ap.add_argument("--min-free", type=float, default=20.0,
                    help="GiB con trong toi thieu truoc khi chay; duoi muc nay thi TU CHOI")
    a = ap.parse_args()

    log = a.log or f"{a.work}/measure_N{a.n_train}.log"

    # Bao truoc tinh trang RAM truoc khi chay, de biet nguoi khac dang chiem bao nhieu
    with open("/proc/meminfo") as fh:
        mi = {l.split(":")[0]: int(l.split()[1]) for l in fh}
    tot = mi["MemTotal"] / 2**20
    avail = mi["MemAvailable"] / 2**20
    print(f"RAM truoc khi chay : {tot - avail:.1f} GiB dang dung / {tot:.1f} GiB tong"
          f"  -> con {avail:.1f} GiB")
    print(f"N_TRAIN            : {a.n_train}")
    print(f"log                : {log}\n")

    # Tu choi chay khi RAM con qua it. Lao vao chay tren phan con thua se lam
    # OOM killer ban loan xa, co the giet ca sshd va lam mat quyen vao may.
    if avail < a.min_free:
        print(f"TU CHOI CHAY: chi con {avail:.1f} GiB, can it nhat {a.min_free:.1f} GiB.")
        print("Tim xem con tien trinh nao con sot lai tu lan chay truoc:")
        print("  ps -eo pid,ppid,etime,rss,args --sort=-rss | grep '[p]ython' | head")
        print("Worker mo coi co PPID = 1. Giet chung roi chay lai.")
        print("Biet chac minh dang lam gi thi ha nguong bang --min-free.")
        return 1

    threading.Thread(target=watch, daemon=True).start()

    env = {**os.environ, "PYTHONHASHSEED": "0",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}

    r = subprocess.run([sys.executable, "-c",
                        "import torch; print('torch.get_num_threads() =', torch.get_num_threads())"],
                       env=env, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    _m = re.search(r"get_num_threads\(\)\s*=\s*(\d+)", r.stdout)
    pre_threads = int(_m.group(1)) if _m else None

    cmd = [sys.executable, "-u", "main.py", "--mode", "train",
           "--val", "--k_list", "7", "--radii", "18",
           "--seed", str(a.seed), "--device_id", "0"]
    if a.use_region_gru:
        cmd.append("--use_region_gru")
    print(" ".join(cmd))
    print("bat dau:", datetime.datetime.now().strftime("%H:%M:%S"), flush=True)

    t0 = time.time()
    load_s, n_params, threads, p = None, None, pre_threads, None
    try:
        with open(log, "w") as f:
            # start_new_session: tien trinh con thanh TRUONG NHOM tien trinh rieng.
            # Nho vay khi dung co the giet CA NHOM. Khong co no thi dataloader
            # worker song sot lai sau khi cha bi kill, thanh mo coi, giu nguyen
            # hang chuc GiB RAM cho toi khi co nguoi phat hien.
            p = subprocess.Popen(cmd, cwd=a.repo, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, start_new_session=True)
            proc["pid"] = p.pid
            for line in p.stdout:
                out = f"[{(time.time()-t0)/60:6.1f}m] {line}"
                f.write(out)
                # chi in dong co nghia, bo qua thanh tien trinh tqdm
                if "it/s" not in line and "s/it" not in line:
                    print(out, end="", flush=True)

                m = re.search(r"Data loading time:\s*([\d.]+)", line)
                if m:
                    load_s = float(m.group(1))
                m = re.search(r"total params:\s*([\d,]+)", line)
                if m:
                    n_params = int(m.group(1).replace(",", ""))
                m = re.search(r"get_num_threads\(\)\s*=\s*(\d+)", line)
                if m:
                    threads = int(m.group(1))

                # dung ngay sau khi epoch 1 train xong
                if line.startswith("Train Loss - Total"):
                    print("\n[da do xong epoch 1 -> dung tien trinh con]", flush=True)
                    break
    finally:
        stop = True
        if p is not None:
            try:
                pgid = os.getpgid(p.pid)
            except ProcessLookupError:
                pgid = None
            if pgid is not None:
                for sig, cho in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
                    try:
                        os.killpg(pgid, sig)
                    except ProcessLookupError:
                        break
                    het = time.time() + cho
                    while time.time() < het:
                        try:
                            os.killpg(pgid, 0)     # tin hieu 0 = chi hoi "con song khong"
                        except ProcessLookupError:
                            break
                        time.sleep(0.5)
                    else:
                        continue                   # het gio, thu tin hieu manh hon
                    break
            try:
                p.wait(timeout=5)
            except Exception:
                pass
            # kiem thuc te: RAM co duoc tra lai khong
            time.sleep(2)
            with open("/proc/meminfo") as fh:
                mi2 = {l.split(":")[0]: int(l.split()[1]) for l in fh}
            sau = mi2["MemAvailable"] / 2**20
            print(f"[da dung ca nhom tien trinh; RAM con trong: {sau:.1f} GiB"
                  f"  (truoc khi chay: {avail:.1f} GiB)]")
            if sau < avail - 2:
                print("  CANH BAO: RAM chua duoc tra lai het. Kiem tien trinh mo coi:")
                print("  ps -eo pid,ppid,etime,rss,args --sort=-rss | grep '[p]ython' | head")

    _, _, free = shutil.disk_usage(a.work)
    print()
    print("=" * 56)
    print(f"N_TRAIN        : {a.n_train}")
    print(f"RAM cua LAN CHAY NAY : {peak['proc']:.1f} GiB"
          f"   <- con so de ngoai suy  ({MEM_KIND['name']})")
    print(f"RAM toan may   : {peak['ram']:.1f} GiB / {tot:.1f} GiB"
          f"   (nen truoc khi chay: {tot - avail:.1f} GiB cua nguoi khac)")
    print(f"VRAM dinh      : {peak['vram']} MiB  (chi tien trinh con)")
    print(f"Data loading   : {load_s} giay   (~219s = NAP cache, ~1921s = DANG DUNG)")
    print(f"So tham so     : {n_params:,}" if n_params else "So tham so     : khong doc duoc")
    print(f"CPU threads    : {threads}")
    print(f"Thoi gian      : {(time.time()-t0)/60:.1f} phut")
    print(f"Dia con trong  : {free/2**30:.1f} GB")
    print("=" * 56)
    print("\nDAY KHONG PHAI KET QUA. Chay 1 epoch roi dung -> khong ghi vao runs.jsonl.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
