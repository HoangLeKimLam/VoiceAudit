# -*- coding: utf-8 -*-
"""B4V (lanes/P4/moi_1116/BAO_B4V.md, 26/11): mau am kho TIENG VIET ngoai mien cho cot xoa W6B2.
  bang    : tam_b4v.pkl = tam_b2.pkl + nhom "d" (y 0) o CUOI: N3 = <= 3 dinh cao nhat / tep (cach >= 0,3 s) cua TB logit DAY
            3 seed W6B2 (_w6b2, _w6b2_s1, _w6b2_s2 = cot xoa ung vien) tren tep VI cua p4_hoc_am_ngoai (cvvi_hoc / fosd_hoc / vlsp_hoc,
            «chi hoc lam am», roi han cac bo cham p4_that_ngoai_*); fold = bam nguoi (nhu B2 N2)
  gop_oof : oof_ft_w6b4v{,_s1,_s2}.npy -> oof_ft_w6b4vm3.npy (= b3.gop_oof, tag khac)
  gop_day : day_ft_w6b4v{,_s1,_s2}_<bo>.pkl -> day_ft_w6b4vm3_<bo>.pkl
  python experts/P4/n1126/b4v/b4v.py bang | gop_oof [--tags ..] | gop_day --bo ..."""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1118", "b2"))
from experts.P4 import common as C  # noqa: E402
import b2  # noqa: E402
import b3  # noqa: E402

CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_b4v")
TAM_B2 = os.path.join(KHO, "experts", "P4", "cache", "n1120_b2", "tam_b2.pkl")
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft")
BO = "p4_hoc_am_ngoai"


def bang(a) -> None:
    import tt
    os.makedirs(CD, exist_ok=True)
    T = pickle.load(open(TAM_B2, "rb")); n0 = len(T["id"])
    D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{BO}.pkl"), "rb")) for t in ("_w6b2", "_w6b2_s1", "_w6b2_s2")]
    tb = tt.tep_bo(BO); rows = []; nf = 0
    for i in sorted(set(D[0]).intersection(D[1], D[2])):
        if i not in tb or str(tb[i][1].get("lang")) != "vi":
            continue
        v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v); s = np.mean([x[:m] for x in v], 0); o = []
        for t in np.argsort(-s):
            if all(abs(int(t) - q) >= 15 for q in o):
                o.append(int(t))
            if len(o) == 3:
                break
        wav, meta = tb[i][0], tb[i][1]; nf += 1
        for t in o:
            rows.append((i, (t + 0.5) * C.DT, b2.fold_nguoi(str(meta.get("person"))), True, "hoc_am_ngoai_vi", wav))
    m = len(rows)
    new = {"id": np.array([r[0] for r in rows]), "tc": np.array([r[1] for r in rows]), "nhom": np.array(["d"] * m),
           "y": np.zeros(m, T["y"].dtype), "x1": np.full(m, np.nan), "fold": np.array([r[2] for r in rows], T["fold"].dtype),
           "vi": np.array([r[3] for r in rows]), "real": np.ones(m, bool), "vss": np.zeros(m, bool), "kind": np.array([r[4] for r in rows]),
           "fade": np.full(m, np.nan), "h6": np.full(m, np.nan), "h6m": np.full(m, np.nan)}
    T2 = {k: (np.concatenate([T[k], new[k]]) if k != "wav" else {**T["wav"], **{r[0]: r[5] for r in rows}}) for k in T}
    assert (T2["id"][:n0] == T["id"]).all() and set(T2) == set(T)
    p = os.path.join(CD, "tam_b4v.pkl"); pickle.dump(T2, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    f = np.array([r[2] for r in rows])
    print(f"tam_b4v: {n0} + d {m} (N3 {BO} vi: {nf} tep, fold {np.bincount(f, minlength=5).tolist()}) = {len(T2['id'])}; wav {len(T2['wav'])}")


def gop_oof(a) -> None:
    b3.TAGS, b3.RA = tuple(a.tags), a.ra; b3.gop_oof(a)


def gop_day(a) -> None:
    b3.TAGS, b3.RA = tuple(a.tags), a.ra; b3.gop_day(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bang", "gop_oof", "gop_day"])
    ap.add_argument("--bo", nargs="+", default=[]); ap.add_argument("--tags", nargs="+", default=["_w6b4v", "_w6b4v_s1", "_w6b4v_s2"]); ap.add_argument("--ra", default="_w6b4vm3")
    a = ap.parse_args(); {"bang": bang, "gop_oof": gop_oof, "gop_day": gop_day}[a.cmd](a)
