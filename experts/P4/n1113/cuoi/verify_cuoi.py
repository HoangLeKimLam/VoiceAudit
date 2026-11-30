# -*- coding: utf-8 -*-
"""Ban CUOI verify_v1 (P0 13/11: goi nop kem mo hinh hoc tren TOAN BO du lieu; CONTEXT #253). Cung cong thuc cham_bo_moi.hoc_fold
(ghep = 3 HGB seed 0/1/2, xoa = HGB can lop; dac trung arm_verify.file_feats tren p6 = fu_<p6_tron>), nhung:
  - tap hoc = MOI tep natvi / naten (fold "5" khong ton tai -> khong giu fold); dac trung van la dac trung OOF (nhu luc hoc tung fold);
  - Ridge «do bat ngo» ban toan bo (tep that moi fold, lay mau 30 %, seed 0) de san pham tinh dac trung.
  python experts/P4/n1113/cuoi/verify_cuoi.py --p6-tron ft4vh --ra vft4vh --jobs 6  -> experts/P4/cuoi/verify_<ra>.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import arm_surprise as S  # noqa: E402
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4 import arm_verify as V  # noqa: E402

OUT = os.path.join(C.P4, "cuoi")


def ridge_toan_bo(items: dict):
    from sklearn.linear_model import Ridge
    real = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]]
    rng, Xs, Ys = np.random.default_rng(0), [], []
    for i in real:
        X, Y = S.lagged(C.frames(i), 4); keep = rng.random(len(X)) < 0.3
        Xs.append(X[keep]); Ys.append(Y[keep])
    return Ridge(alpha=10.0).fit(np.vstack(Xs), np.vstack(Ys))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--p6-tron", dest="p6", required=True); ap.add_argument("--ra", required=True); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{a.p6}.pkl"), "rb"))
    items = C.items_nat()
    ridges = CB.surprise_folds(items)                                   # dac trung OOF (nhu luc hoc tung fold)
    Fc = CB.dac_trung_nat(ridges, a.jobs, V.file_feats)
    mg, mx = CB.hoc_fold(Fc, items, 5, {})                             # fold 5 khong ton tai -> hoc tren MOI tep
    rf = ridge_toan_bo(items)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"verify_{a.ra}.pkl")
    pickle.dump({"mg": mg, "mx": mx, "ridge": rf, "p6_tron": a.p6, "w_xoa": 0.5, "n_tep": len(Fc),
                 "ghi_chu": "ban toan bo du lieu; dac trung = arm_verify.file_feats; ghep = TB xac suat 3 HGB, xoa = HGB can lop tron logit voi p6 (w 0,5)"},
                open(p, "wb"))
    print(f"verify cuoi {a.ra}: {len(Fc)} tep hoc -> {p}")


if __name__ == "__main__":
    main()
