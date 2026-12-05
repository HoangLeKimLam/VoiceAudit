# -*- coding: utf-8 -*-
"""04/12 (P0 tra loi 04/12 toi §1): TINH LAI INT8 cho cac tep OOF FT-4v con mang diem FP32.
int8_ft4v.ds_tep / h32 (qua I8.ds_tep) chi lay tep co meta.fold == k, nen 3 086 tep goc (fold nguoi noi k, meta.fold khac) giu diem fp32 cua
cung mo hinh fold k. O day: tap = DIEU KIEN CU BO meta.fold == k (tep natvi / naten khong lockbox co trong boundary_oof_ft4v_f{k}), TRU tep da
co int8 -> chay than XLS-R int8 MOT lan + 6 dau FT-4v (3 nen ft4v / ft4vs1 / ft4vs2 x int8 'q' / fp32 'h'), y het int8_ft4v.diem / q06_i8_day.diem_n.
KHONG ghi de tep cu: ra experts/P4/cache/n1204_int8/<nen><q|h>_f{k}_s{j}of{m}.pkl.
  trich --fold k --shard j --nshard m       (CPU 1 luong, ~RTF 2,9)
  dem                                        : so tep thieu int8 theo fold (khong chay mo hinh)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as I8  # noqa: E402

CD = os.path.join(KHO, "experts", "P4", "cache", "n1204_int8")
TAGS = ("ft4v", "ft4vs1", "ft4vs2")


def ds_du(fold: int) -> list:
    """[(id, wav)] nhu I8.ds_tep nhung KHONG loc meta.fold (ham thuan theo dia)."""
    oof = pickle.load(open(os.path.join(I8.CACHE, f"boundary_oof_ft4v_f{fold}.pkl"), "rb")); out = []
    for s in I8.SETS:
        for e in json.load(open(os.path.join(KHO, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in oof and not e.get("meta", {}).get("lockbox") and e.get("wav"):
                out.append((e["id"], os.path.normpath(os.path.join(KHO, "data_labels", "realistic_v4", e["wav"]))))
    return sorted(out)


def thieu(fold: int) -> list:
    co = {i for i, _ in I8.ds_tep(fold)}
    return [x for x in ds_du(fold) if x[0] not in co]


def trich(a) -> None:
    from experts.P4.n1111.q06_i8_day import day as DAY
    sys.path.insert(0, I8.HT)
    from v6.product.fthead import FTHead
    os.makedirs(CD, exist_ok=True)
    ds = I8.chia(thieu(a.fold), a.shard, a.nshard)
    mq, L12, ln, fx = I8.nap()
    Hs = {f"{t}{h}": FTHead(os.path.join(I8.CACHE, f"ft_{t}_f{a.fold}.pt"), L12, ln, int8=(h == "q")) for t in TAGS for h in "qh"}
    assert all(H.first == 0 and len(H.layers) == 12 for H in Hs.values())
    out, t0, dur = {k: {} for k in Hs}, time.time(), 0.0
    for n, (i, w) in enumerate(ds):
        y = I8.doc(w); dur += len(y) / I8.SR
        for k, p in DAY.diem_n(mq, Hs, fx, y).items():
            out[k][i] = p.astype(np.float16)
        if n % 25 == 0:
            print(f"  {n}/{len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    for k in Hs:
        p = os.path.join(CD, f"{k}_f{a.fold}_s{a.shard}of{a.nshard}.pkl")
        pickle.dump(out[k], open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich fold {a.fold} shard {a.shard}/{a.nshard}: {len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s -> {CD}", flush=True)


def dem(a) -> None:
    for k in range(5):
        d, c = ds_du(k), I8.ds_tep(k); t = thieu(k)
        print(f"fold {k}: tap du {len(d)}, da int8 {len(c)}, thieu {len(t)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "dem"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args(); {"trich": trich, "dem": dem}[a.cmd](a)
