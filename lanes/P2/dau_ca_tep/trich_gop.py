# -*- coding: utf-8 -*-
"""P2 — TRICH vector gop XLS-R (tang 8 / 12 / 16, trung binh + do lech chuan = 6144 chieu, dung ham Product.encode cua san pham) cho cac bo
chua co vector (scrapevi, scrapeen, p2x...). Chay tren GPU fp32 (va luc chay nhu lanh_tinh/chay_gpu.py, khong sua ma san pham).
Am thanh nap qua K1 co ban (vaudit.k1.check) nhu san pham; tep K1 tu choi (04) bi bo qua va ghi vao danh sach `bo`.

Ra: .tmp_v6/cache/p2_gop_<bo>.npz = {ids, X (n, 6144) float32, bo (id bi bo qua)}. Chay lai thi noi tiep.

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/dau_ca_tep/trich_gop.py --sets scrapevi scrapeen"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "lanh_tinh"))
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
LUU_MOI = 200


def duong(bo: str) -> str:
    return os.path.join(CACHE, f"p2_gop_{bo}.npz")


def nap(bo: str) -> tuple[list[str], list[np.ndarray], list[str]]:
    if not os.path.exists(duong(bo)):
        return [], [], []
    z = np.load(duong(bo), allow_pickle=False)
    return [str(i) for i in z["ids"]], list(z["X"]), [str(i) for i in z["bo"]]


def luu(bo: str, ids: list[str], X: list[np.ndarray], skip: list[str]) -> None:
    tmp = duong(bo) + ".tmp.npz"
    np.savez(tmp, ids=np.array(ids), X=np.stack(X).astype(np.float32) if X else np.zeros((0, 6144), np.float32), bo=np.array(skip, dtype=str))
    os.replace(tmp, duong(bo))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["scrapevi", "scrapeen"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import chay_gpu as G
    G.va_gpu()
    from v6 import common as C
    from v6.product.pipeline import Product
    from vaudit import k1
    P = Product(thr="thresholds_v9F.json", threads=2)
    P.ft = None                                                     # khong can diem khung FT khi chi lay vector gop
    for bo in a.sets:
        man = json.load(open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
        ids, X, skip = nap(bo)
        done = set(ids) | set(skip)
        todo = [e for e in man if e["id"] not in done]
        todo = todo[:a.limit] if a.limit else todo
        print(f"{bo}: da co {len(ids)} · bo qua {len(skip)} · con {len(todo)}", flush=True)
        t0 = time.time()
        for n, e in enumerate(todo, 1):
            ck = k1.check(C.abs_wav(e["wav"]), extended=False)
            if ck["decision"] in ("04", "tu_choi") or not ck.get("channels"):
                skip.append(e["id"])
            else:
                ids.append(e["id"])
                X.append(P.encode(np.asarray(ck["channels"][0], np.float32))[1])
            if n % LUU_MOI == 0 or n == len(todo):
                luu(bo, ids, X, skip)
                print(f"  {bo} {n}/{len(todo)} · {(time.time() - t0) / n:.2f} s/tep", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
