# results/

Moi lan chay ghi MOT file: `runs/<branch>_seed<NN>.json`
`<branch>` la `base` hoac `bigru`. `<NN>` la seed, 2 chu so (00..14).
30 file = 15 seed x 2 nhanh.

Mot file mot run -> hai nguoi chay song song khong bao gio cham vao cung mot
file -> khong co xung dot git. Khong bao gio ghi chung vao mot file.

## Noi dung moi file

14 truong, dung ten nhu trong BRIEF_B.md muc 2.1:
commit_sha, seed, branch, auprc, split_fp, train_hash, patch_hash,
n_params, python_version, n_antigens, duration_sec, ran_parallel,
gpu_name, timestamp

## Run hong

KHONG xoa file. Ghi de file do thanh:
    {"status": "void", "void_reason": "<ly do>"}
Bang chung phai truy nguoc duoc; mot run bien mat khong dau vet la dieu
CLAUDE.md cam.

## Gop lai

    python results/collect.py

Script kiem tra roi ghi `results/runs.jsonl`. Thoat ma 1 neu co van de.
`runs.jsonl` KHONG duoc commit -- no la file sinh ra. Ai can thi tu chay
collect.py, nhu vay ban cua moi nguoi chac chan khop voi 30 file goc.
