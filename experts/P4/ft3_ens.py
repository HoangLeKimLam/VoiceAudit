# -*- coding: utf-8 -*-
"""P4 - ensemble thanh vien FT (FT-2 / FT-3r B / D' / seed khac): TRUNG BINH LOGIT theo khung, tung fold, ra mot tag moi cung dinh dang FT-3r
(.tmp_v6/cache/boundary_oof_<ten>_f<k>.pkl + experts/P4/oof/ft_<ten>_f<k>_<bo>.pkl) -> dung lai ft3_ghep / ft3_so / cham_bo_moi --p6-tron nhu mot FT don.
Moi thanh vien deu la OOF cung fold (hoc tren fold != k) -> ensemble van la OOF.
  python -m experts.P4.ft3_ens --ten e3 --tags ft2 ft3b ft3d"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

from experts.P4 import common as C
from experts.P4.ft3_ghep import BO, lg


def tb(ds: list) -> dict:
    """{id: (T, 6)} trung binh logit tren cac thanh vien co du id (cat theo T ngan nhat)."""
    out = {}
    for i in set.intersection(*(set(d) for d in ds)):
        n = min(len(d[i]) for d in ds)
        z = np.mean([lg(d[i][:n]) for d in ds], 0)
        out[i] = (1 / (1 + np.exp(-z))).astype(np.float16)
    return out


def main(ten: str, tags: list) -> None:
    for k in range(5):
        p = lambda t: os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{t}_f{k}.pkl")
        o = tb([pickle.load(open(p(t), "rb")) for t in tags])
        pickle.dump(o, open(p(ten), "wb"))
        n_bo = 0
        for bo in BO:
            q = lambda t: os.path.join(C.OOF_DIR, f"ft_{t}_f{k}_{bo}.pkl")
            if all(os.path.exists(q(t)) for t in tags):
                pickle.dump(tb([pickle.load(open(q(t), "rb")) for t in tags]), open(q(ten), "wb")); n_bo += 1
        print(f"fold {k}: {ten} = mean logit {tags}: nat {len(o)} tep, {n_bo}/{len(BO)} bo", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ten", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    main(a.ten, a.tags)
