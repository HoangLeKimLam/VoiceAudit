# -*- coding: utf-8 -*-
"""Dong goi H6I8 (lanes/P4/dong_goi_1115): hoc LAI 5 mo hinh fold + fold 5 cua verify_v1 (cung cong thuc cham_bo_moi.hoc_fold, khong sua ma cu)
de score.py --fold k kiem khop OOF. Luu mo hinh + Ridge bat ngo tung fold; kiem: cham lai OOF tu mo hinh hoc lai phai TRUNG oof/v<tag>.pkl.
  python experts/P4/n1115/dong_goi/verify_folds.py --tag ft4vh --jobs 4   -> experts/P4/cache/n1115_dong_goi/verify_v<tag>_folds.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import arm_verify as V  # noqa: E402
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1113.cuoi import verify_cuoi as VC  # noqa: E402

OUT = os.path.join(C.P4, "cache", "n1115_dong_goi")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{a.tag}.pkl"), "rb"))
    items = C.items_nat()
    ridges = CB.surprise_folds(items)
    Fc = CB.dac_trung_nat(ridges, a.jobs, V.file_feats)
    pickle.dump(Fc, open(os.path.join(OUT, f"Fc_{a.tag}.pkl"), "wb"))
    oof = pickle.load(open(os.path.join(C.OOF_DIR, f"v{a.tag}.pkl"), "rb"))
    M = {}
    for f in range(6):
        mg, mx = CB.hoc_fold(Fc, items, f, {})
        M[f] = {"mg": mg, "mx": mx}
        if f < 5:
            d = [np.abs(CB.cham(Fc[i], mg, mx).astype(np.float16).astype(np.float32) - np.asarray(oof[i], np.float32)[:Fc[i]["T"]]).max(0)
                 for i in Fc if items[i]["fold"] == f]
            d = np.array(d)
            print(f"fold {f}: {len(d)} tep; max|Δ| so oof/v{a.tag}.pkl cot ghep {d[:, 0].max():.2e}, cot xoa {d[:, 1].max():.2e}", flush=True)
    rf = VC.ridge_toan_bo(items)
    pickle.dump({"M": M, "ridges": ridges + [rf], "p6_tron": a.tag, "w_xoa": 0.5}, open(os.path.join(OUT, f"verify_v{a.tag}_folds.pkl"), "wb"))
    cu = os.path.join(C.P4, "cuoi", f"verify_v{a.tag}.pkl")
    if os.path.exists(cu):                                            # fold 5 hoc lai vs ban cuoi verify_cuoi.py (phai trung)
        q = pickle.load(open(cu, "rb")); ids = list(Fc)[:300]
        d = max(float(np.abs(CB.cham(Fc[i], M[5]["mg"], M[5]["mx"]) - CB.cham(Fc[i], q["mg"], q["mx"])).max()) for i in ids)
        print(f"fold 5 hoc lai vs {cu}: max|Δ| tren {len(ids)} tep {d:.2e}")
    print("xong ->", os.path.join(OUT, f"verify_v{a.tag}_folds.pkl"))


if __name__ == "__main__":
    main()
