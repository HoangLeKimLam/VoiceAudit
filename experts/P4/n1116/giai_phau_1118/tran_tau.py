# -*- coding: utf-8 -*-
"""giai_phau_1118: tran 7b neu k tep that co max cot xoa cao nhat (gai ngoai lai) duoc "sua" (bo khoi tap dat tau) — CHI chan doan.
tau(lg, f) = phan vi 0,995 "higher" max cot 1 tep that cung ngon ngu fold khac (nhu Ctx9.th, vi bo VSS). Them bat = moi xoa nhom duoi_tau
co raw >= tau moi; them fp = tep that fold f co max >= tau moi (moi tep 1 dong). Xap xi: bo qua tran 2 dong / khuc va giai ma A2X.
  python experts/P4/n1116/giai_phau_1118/tran_tau.py"""
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gp_nat import CD, f1, tran  # noqa: E402


def tau(mx: dict, fold: dict, drop: set) -> dict:
    return {f: float(np.quantile([v for i, v in mx.items() if fold[i] != f and i not in drop], 0.995, method="higher")) for f in range(5)}


def main() -> None:
    sys.path.insert(0, KHO); from v6.boundary import detect as D
    M = {lg: {x["id"]: x for x in json.load(open(f"{KHO}/data_labels/v6/{s}/manifest.json")) if x["cfg"] == "goc" and not x["meta"].get("level2")
              and x["meta"].get("source") != "vss"} for lg, s in (("vi", "natvi"), ("en", "naten"))}
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        b = f"gt_p4_ge_fbgme3f3_{s}_ns005"; B = pickle.load(open(f"{KHO}/.tmp_v6/cache/boundary_oof_{b}.pkl", "rb"))
        d = pickle.load(open(os.path.join(CD, f"nat_{b}.pkl"), "rb"))
        for lg in ("vi", "en"):
            mx = {i: float(np.asarray(B[i])[:, 1].max()) for i in M[lg] if i in B}; fold = {i: D.person_fold(M[lg][i]["meta"]) for i in mx}
            X = [o for o in d["xoa"] if o["lg"] == lg]; Dg = [o for o in d["dong"] if o["lg"] == lg]
            tp = sum(o["cat"] == "tp" for o in Dg); fp = len(Dg) - tp; hr = sum(o["cat"] == "ok" for o in X); F0 = f1(tp, fp, len(X), hr)
            t0 = tau(mx, fold, set()); top = sorted(mx, key=mx.get, reverse=True)
            out = []
            for k in (0, 1, 2, 3, 5):
                t = tau(mx, fold, set(top[:k]))
                them = sum(o["cat"] == "duoi_tau" and o["raw"] >= t[o["fold"]] for o in X)
                vu = sum(mx[i] >= t[fold[i]] and mx[i] < t0[fold[i]] for i in mx if i not in top[:k])
                out.append(f"k={k}: τ {min(t.values()):.4f}–{max(t.values()):.4f}, +{them} bắt, +{vu} tệp thật, 7b {tran(tp, fp + vu, len(X), hr, them_bat=them):.3f}")
            print(f"{s} {lg} 7b {F0:.3f} | " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
