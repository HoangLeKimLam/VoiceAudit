# -*- coding: utf-8 -*-
"""Luong X 11/12: cong buoc 0 B1 (BAO_X.md §6). Muc thanh vien, fold 0, hang nhom a cua tam_g6; nguong = diem tep that hang 2 trong fold 0.
  .venv/bin/python experts/P4/n1211/x/cong0g.py [--x oof_x] [--nen oof_nen]"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
TOL = 0.5


def danh(o, T, it, RC):
    r = {}
    a = (T["nhom"] == "a") & (T["fold"] == 0) & ~T["vss"] & ~np.isnan(o); idx = np.where(a)[0]
    by = {}
    for k in idx:
        by.setdefault(T["id"][k], []).append(k)
    for lang, vi in (("vi", True), ("en", False)):
        ids = [i for i in by if bool(T["vi"][by[i][0]]) == vi]
        mx = sorted((max(o[k] for k in by[i]) for i in ids if T["real"][by[i][0]]), reverse=True); thr = mx[1]
        bat = nm = 0
        for i in ids:
            if T["real"][by[i][0]]:
                continue
            tc = T["tc"][by[i]]; s = o[by[i]]
            for e in it[i]["meta"].get("edits", []):
                if RC.is_segment(e) and RC.edit_type(e) == "ghep":
                    for t in (float(e["start"]), float(e["end"])):
                        nm += 1; w = np.abs(tc - t) <= TOL; bat += bool(w.any() and s[w].max() >= thr)
        r[lang] = (bat, nm, len(mx), thr)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--x", default=os.path.join(C.P4, "cache/n1211_x/oof_g6x_f0.npy"))
    ap.add_argument("--nen", default=os.path.join(C.P4, "cache/n1118_vong/ft8/oof_g6_f0.npy")); a = ap.parse_args()
    from v6.natural import req_check as RC
    T = pickle.load(open(os.path.join(C.P4, "cache/n1122_g6/tam_g6.pkl"), "rb")); it = C.items_nat(); N = len(T["y"])
    R = {}
    for nm, p in (("nen", a.nen), ("x", a.x)):
        x = np.load(p); o = np.full(N, np.nan); o[x[:, 0].astype(int)] = x[:, 1]; R[nm] = danh(o, T, it, RC)
    g = {}
    for lang in ("vi", "en"):
        (b0, m0, n0, t0), (b1, m1, n1, t1) = R["nen"][lang], R["x"][lang]; assert m0 == m1 and n0 == n1
        print(f"{lang}: bat {b0} -> {b1} / {m0} mep (Δ {b1 - b0:+d}); tep that fold 0 {n0}; nguong (hang 2) nen {t0:.3f} / X {t1:.3f}", flush=True)
        g[lang] = b1 - b0
    c = {"vi >= +10": g["vi"] >= 10, "en >= -3": g["en"] >= -3}
    print("CONG B1:", c, "=>", "QUA" if all(c.values()) else "TRUOT")


if __name__ == "__main__":
    main()
