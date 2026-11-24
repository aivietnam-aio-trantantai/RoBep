#!/usr/bin/env python3
"""Gop cac file ket qua don le thanh runs.jsonl va kiem tra tinh nhat quan.

Moi lan chay ghi mot file: results/runs/<branch>_seed<NN>.json
Script nay doc tat ca, kiem tra, roi ghi results/runs.jsonl

Chay:  python results/collect.py
Thoat ma 0 = sach. Ma 1 = co van de, DUNG dung runs.jsonl cho toi khi sua xong.
"""

import json
import pathlib
import sys

RUNS_DIR = pathlib.Path(__file__).parent / "runs"
OUT = pathlib.Path(__file__).parent / "runs.jsonl"

REQUIRED = [
    "commit_sha", "seed", "branch", "auprc", "split_fp", "train_hash",
    "patch_hash", "n_params", "python_version", "n_antigens",
    "duration_sec", "ran_parallel", "gpu_name", "timestamp",
]

# Phai giong nhau o MOI run, neu khong thi khong ghep cap duoc
INVARIANT = ["commit_sha", "split_fp", "train_hash", "patch_hash",
             "python_version", "n_antigens"]

# Loi im lang #7: co --use_region_gru khong an thi n_params van la cua nhanh goc
N_PARAMS = {"base": 4_758_039, "bigru": 5_725_239}

problems = []
runs = []
voided = []


def main():
    if not RUNS_DIR.is_dir():
        print(f"LOI: khong thay thu muc {RUNS_DIR}")
        return 1

    files = sorted(RUNS_DIR.glob("*.json"))
    if not files:
        print(f"LOI: khong co file .json nao trong {RUNS_DIR}")
        return 1

    for f in files:
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            problems.append(f"{f.name}: khong phai JSON hop le ({e})")
            continue

        if r.get("status") == "void":
            voided.append((f.name, r.get("void_reason", "(khong ghi ly do)")))
            continue

        missing = [k for k in REQUIRED if k not in r]
        if missing:
            problems.append(f"{f.name}: thieu truong {missing}")
            continue

        # ten file phai khop noi dung
        expect = f"{r['branch']}_seed{int(r['seed']):02d}.json"
        if f.name != expect:
            problems.append(f"{f.name}: ten file khong khop noi dung, phai la {expect}")

        if r["branch"] not in N_PARAMS:
            problems.append(f"{f.name}: branch='{r['branch']}' khong hop le")
        elif r["n_params"] != N_PARAMS[r["branch"]]:
            problems.append(
                f"{f.name}: n_params={r['n_params']} nhung nhanh '{r['branch']}' "
                f"phai la {N_PARAMS[r['branch']]} -- LOI IM LANG #7")

        runs.append((f.name, r))

    # trung lap
    seen = {}
    for name, r in runs:
        key = (r.get("branch"), r.get("seed"))
        if key in seen:
            problems.append(f"trung lap {key}: {seen[key]} va {name}")
        seen[key] = name

    # bat bien
    for field in INVARIANT:
        vals = {r.get(field) for _, r in runs}
        if len(vals) > 1:
            problems.append(f"'{field}' khong dong nhat giua cac run: {sorted(map(str, vals))}")

    # ghep cap: moi seed phai co ca hai nhanh
    by_seed = {}
    for _, r in runs:
        by_seed.setdefault(r.get("seed"), set()).add(r.get("branch"))
    incomplete = sorted(s for s, b in by_seed.items() if b != {"base", "bigru"})

    runs.sort(key=lambda t: (t[1]["branch"], t[1]["seed"]))
    with OUT.open("w") as fh:
        for _, r in runs:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    print(f"Doc {len(runs)} run hop le, {len(voided)} run bi huy (void)")
    for name, reason in voided:
        print(f"   huy: {name} -- {reason}")
    print(f"Da ghi {OUT} ({len(runs)} dong)")

    if incomplete:
        print(f"\nCHUA DU CAP -- cac seed chi co mot nhanh: {incomplete}")
        print("   Phan tich ghep cap o plan.md muc 4 can CA HAI nhanh cho moi seed.")

    if problems:
        print(f"\n{len(problems)} VAN DE:")
        for p in problems:
            print(f"   - {p}")
        print("\nDUNG dung runs.jsonl cho toi khi xu ly xong.")
        return 1

    if incomplete:
        return 1

    print("\nSach. Du 15 cap.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
