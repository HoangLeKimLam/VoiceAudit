# -*- coding: utf-8 -*-
"""HN — MAU AM KHO tu tep THAT tieng Viet ngoai cho tang kiem chung verify_v1 (CONTEXT #280). Nham 7a vi: nguong bi ghim boi duoi tep that.
Nhu cham_bo_moi --p6-tron <tag> --cham-nat --them-hoc p4_hn_vi, nhung NAP CA p6 cua bo hoc them (cham_bo_moi goc chi nap p6 cho --bo).
Bo hoc them = data_labels/v6/p4_hn_vi (gop 7 bo p4_that_ngoai_* vi, 1 002 tep that): MOI dinh ung vien la AM (y = 0 vi tep that);
fold cua tep them = person_fold -> vao phia hoc cua 4 / 5 fold (khong bao gio cham). OOF natvi / naten van tren cung thuoc.
p6 tep them = fu_<tag>_p4_hn_vi (gia tri FT-4v fp — nen H32 khac o than int8; lech nho, ghi trong bao cao).
  python experts/P4/n1115/hn/hn.py --p6-tron ft4vh --ra vft4vhn [--w-them 1.0] [--jobs 6]   -> experts/P4/oof/<ra>.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4 import arm_verify as V  # noqa: E402

BO = "p4_hn_vi"


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--p6-tron", dest="p6", required=True); ap.add_argument("--ra", required=True)
    ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--chi-dem", action="store_true")
    a = ap.parse_args()
    CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{a.p6}.pkl"), "rb"))
    CB.P6_OV[BO] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{a.p6}_{BO}.pkl"), "rb"))
    items = C.items_nat()
    ridges = CB.surprise_folds(items)
    its_h, them, _ = CB.dac_trung(BO, ridges, a.jobs, V.file_feats)
    fold_them = {i: it["fold"] for i, it in its_h.items()}
    ng = sum(int((o["c"] == 0).sum()) for o in them.values()); nx = sum(int((o["c"] == 1).sum()) for o in them.values())
    print(f"{BO}: {len(them)} tep, ung vien ghep {ng}, xoa {nx}, duong {sum(int(o['y'].sum()) for o in them.values())}", flush=True)
    if a.chi_dem:
        return
    Fc = CB.dac_trung_nat(ridges, a.jobs, V.file_feats)
    oof = {}
    for f in range(5):
        mg, mx = CB.hoc_fold(Fc, items, f, {}, them, fold_them)
        for i in [i for i in Fc if items[i]["fold"] == f]:
            oof[i] = CB.cham(Fc[i], mg, mx, 0.5)
        print(f"  fold {f} xong", flush=True)
    print("->", C.save_oof(a.ra, oof), flush=True)


if __name__ == "__main__":
    main()
