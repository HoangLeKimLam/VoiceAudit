# -*- coding: utf-8 -*-
"""Cong buoc 0 H4 (fold 0) cho bien the FT-4v (ft4v5a, ft4v5b) so voi ft4v (cung fold 0, cung thay ft3d, CONTEXT #249 — ghi TRUOC khi co so):
  (1) AUC ung vien ghep vi (b) (bang ung vien m01 cache/n1111_m01_nen_vi/ung.pkl, tep fold 0, khong VSS; diem = cot ghep FT tai khung ung vien) >= ft4v + 0,010
  (2) AUC duoi (ung vien co p ft4v >= 0,5) >= ft4v + 0,010
  (3) proxy sua tay p4_suatay_mophong fold 0: % thao tac bat (ghep: max cot 0 trong +-0,5 s quanh MOI mep >= nguong; xoa: max cot 1 trong +-0,5 s
      quanh moi noi >= nguong; nguong = phan vi 99,5 % max cot tren tep that tu nhien fold 0 cung ngon ngu, CUA CHINH bien the) >= ft4v + 5 diem
  Dat ca 3 -> in "CONG0_DAT <tag>" (job fold 1-4 doc dong nay).
  python experts/P4/n1112/h4_v5a/cong0.py --tag ft4v5a"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CACHE = os.path.join(KHO, ".tmp_v6", "cache")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def cot(o, i, t, c):
    v = o.get(i)
    return np.nan if v is None or t >= len(v) else float(np.asarray(v, np.float32)[t, c])


def mophong(tag: str, nat: dict, items: dict) -> float:
    o = pickle.load(open(os.path.join(C.OOF_DIR, f"ft_{tag}_f0_p4_suatay_mophong.pkl"), "rb"))
    th = {}
    for lg in ("vi", "en"):
        mx = [np.asarray(nat[i], np.float32)[:, :2].max(0) for i, it in items.items()
              if i in nat and it["set"] in C.NAT and it["cfg"] == "goc" and it["real"] and it["fold"] == 0 and it["meta"].get("lang") == lg]
        th[lg] = np.quantile(np.array(mx), 0.995, axis=0)
    man = {e["id"]: e for e in json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_suatay_mophong", "manifest.json"), encoding="utf-8"))}
    bat = n = 0
    for i, P in o.items():
        e = man.get(i)
        if e is None:
            continue
        P = np.asarray(P, np.float32); lg = e["meta"].get("lang")
        for ed in e["meta"].get("edits", []):
            if not str(ed.get("level2", "")).startswith("03"):
                continue
            if ed.get("op") == "xoa_loi":
                ms, c = [ed.get("joint", 0.5 * (ed["start"] + ed["end"]))], 1
            else:
                ms, c = [ed["start"], ed["end"]], 0
            ok = all(P[max(0, int((m - 0.5) / C.DT)):int((m + 0.5) / C.DT) + 1, c].max(initial=0) >= th[lg][c] for m in ms)
            bat += ok; n += 1
    return 100.0 * bat / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--goc", default="ft4v")
    a = ap.parse_args()
    tab = pickle.load(open(os.path.join(C.P4, "cache", "n1111_m01_nen_vi", "ung.pkl"), "rb"))
    items = C.items_nat()
    R = {}
    for t in (a.goc, a.tag):
        o = pickle.load(open(os.path.join(CACHE, f"boundary_oof_{t}_f0.pkl"), "rb"))
        sel = np.where((tab["fold"] == 0) & tab["vi"] & ~tab["vss"])[0]
        s = np.array([cot(o, tab["id"][k], int(tab["t"][k]), 0) for k in sel]); y = tab["y"][sel]
        R[t] = {"s": s, "y": y, "o": o}
    ok = ~np.isnan(R[a.goc]["s"]) & ~np.isnan(R[a.tag]["s"])
    duoi = ok & (R[a.goc]["s"] >= 0.5)
    res = {}
    for t in (a.goc, a.tag):
        res[t] = {"auc": auc(R[t]["y"][ok], R[t]["s"][ok]), "duoi": auc(R[t]["y"][duoi], R[t]["s"][duoi]), "mp": mophong(t, R[t]["o"], items)}
    d = {k: res[a.tag][k] - res[a.goc][k] for k in ("auc", "duoi", "mp")}
    dat = d["auc"] >= 0.010 and d["duoi"] >= 0.010 and d["mp"] >= 5.0
    print(f"{a.goc}: AUC {res[a.goc]['auc']:.4f} duoi {res[a.goc]['duoi']:.4f} mophong {res[a.goc]['mp']:.1f} %")
    print(f"{a.tag}: AUC {res[a.tag]['auc']:.4f} duoi {res[a.tag]['duoi']:.4f} mophong {res[a.tag]['mp']:.1f} %  (n ung vien {int(ok.sum())}, duoi {int(duoi.sum())})")
    print(f"delta: AUC {d['auc']:+.4f} (>= +0,010) duoi {d['duoi']:+.4f} (>= +0,010) mophong {d['mp']:+.1f} diem (>= +5)")
    print(("CONG0_DAT " if dat else "CONG0_BAI ") + a.tag)


if __name__ == "__main__":
    main()
