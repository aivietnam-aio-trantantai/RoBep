"""Independent standard-library MOCK subprocess; never imports project/model code."""

import json
import os
from pathlib import Path
import sys
import time


def main():
    request_path = Path(sys.argv[1]).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("artifact_kind") != "MOCK":
        raise ValueError("Only explicit MOCK requests accepted")
    output = Path(request["output"]).resolve()
    record = request["record"]
    if output.parent != request_path.parent or record.get("artifact_kind") != "MOCK":
        raise ValueError("invalid MOCK artifact location")
    behavior = request["behavior"]
    print("MOCK worker: no training, evaluation, cache or GPU")
    print(json.dumps({key: os.environ.get(key) for key in
                      ("PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}))
    print("MOCK stderr captured", file=sys.stderr)
    if behavior == "failure":
        return 7
    if behavior == "interrupt":
        return 130
    if behavior == "timeout":
        time.sleep(300)  # parent timeout must terminate this process
    if behavior == "missing":
        return 0
    if behavior == "invalid_json":
        output.write_text("{MOCK broken JSON", encoding="utf-8")
        return 0
    if behavior == "train_complete":
        payload = {"artifact_kind": "MOCK", "phase": "train_complete",
                   "attempt_id": record["attempt_id"],
                   "identity": f"{record['branch']}_seed{record['seed']:02d}"}
    else:
        for key in ("checkpoint_path", "protein_predictions_path"):
            if Path(record[key]).resolve().parent != request_path.parent:
                raise ValueError("MOCK artifact outside attempt")
        Path(record["checkpoint_path"]).write_bytes(b"MOCK checkpoint, not model weights\n")
        Path(record["protein_predictions_path"]).write_text(
            '{"artifact_kind":"MOCK","proteins":[]}', encoding="utf-8")
        if behavior == "wrong_params":
            record["n_params"] += 1
        if behavior == "wrong_fingerprint":
            record["val_split_fp"] = "0" * 12
        payload = record
    output.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
