# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.3a) — de cu theo cau: con THU HANG khi mat MUC? Tren bo dieu kien (vang / kenh / loc), theo cond:
  phu_002 = % moc that (+-100 ms) co dinh fuse1 trong top-k (8 / 16 s) voi san 0,02 (nhu verify_v1)
  phu_0   = nhu tren nhung KHONG san (top-k tuong doi trong tep)
  top1 / top3 = % moc that la dinh cao nhat / trong 3 dinh cao nhat cua tep (theo cot cung loai)
  max_tb  = trung vi max cot tren tep (thay MUC tut).
  PYTHONPATH=. python -X utf8 experts/P4/do_de_cu_tuong_doi.py --bo p4_dieukien p4_dieukien_kenh p4_dieukien_loc   -> experts/P4/dem/DE_CU_TUONG_DOI.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C


def dinh(col: np.ndarray, floor: float, k: int) -> np.ndarray:
    pk, pr = find_peaks(np.asarray(col, float), height=floor if floor > 0 else None, distance=C.D.MAXD)
    h = pr["peak_heights"] if floor > 0 else np.asarray(col, float)[pk]
    return pk[np.argsort(-h)][:k]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", nargs="+", default=["p4_dieukien", "p4_dieukien_kenh"]); a = ap.parse_args()
    items = C.items_nat(); goc = C.fuse1()
    L = ["# De cu tuong doi (khong san) — fuse1, theo cond (CONTEXT §19.3a)", "",
         "| bo | cond | loai | n moc | phu san 0,02 | phu khong san | moc = dinh top-1 | moc trong top-3 | max cot trung vi |", "|---|---|---|---|---|---|---|---|---|"]
    for bo in a.bo:
        p = os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl")
        if not os.path.exists(p):
            L.append(f"| {bo} | (chua co fuse1_{bo}.pkl) | | | | | | | |"); continue
        recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
        S = pickle.load(open(p, "rb"))
        srcs = {r["src"] for r in recs}
        recs = recs + [{"id": s, "src": s, "meta": items[s]["meta"]} for s in srcs if s in items and s in goc]
        S = {**S, **{s: goc[s] for s in srcs if s in goc}}
        acc = defaultdict(lambda: [0, 0, 0, 0, 0, []])
        for r in recs:
            if r["id"] not in S:
                continue
            P = np.asarray(S[r["id"]], np.float32); T = len(P)
            cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1] if r["id"] != r["src"] else "goc"
            k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8
            g, x = C.joints2(r["meta"])
            for c, js, nm in ((0, g, "ghep"), (1, x, "xoa")):
                if not js:
                    continue
                d2, d0, d3 = dinh(P[:, c], 0.02, k), dinh(P[:, c], 0.0, k), dinh(P[:, c], 0.0, 3)
                s = acc[(cond, nm)]; s[5].append(float(P[:, c].max()))
                near = lambda pk, j: any(abs((t + 0.5) * C.DT - j) <= C.TOL for t in pk)   # noqa: E731
                for j in js:
                    s[0] += 1; s[1] += near(d2, j); s[2] += near(d0, j); s[3] += near(d0[:1], j); s[4] += near(d3, j)
        for (cond, nm), (n, a2, a0, t1, t3, mx) in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0] != "goc", kv[0][0])):
            L.append(f"| {bo} | {cond} | {nm} | {n} | {a2 / n:.0%} | {a0 / n:.0%} | {t1 / n:.0%} | {t3 / n:.0%} | {np.median(mx):.3f} |")
    p = os.path.join(C.DEM, "DE_CU_TUONG_DOI.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)


if __name__ == "__main__":
    main()
