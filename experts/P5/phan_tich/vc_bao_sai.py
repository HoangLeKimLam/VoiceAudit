# -*- coding: utf-8 -*-
"""P5 · 07/12: dau giong may co BAO NHAM tep DOI GIONG AI (VC, nhan 02 - khong phai giong may 03) khong?
Ly do: t4wTsC (them codec tai tong hop vao tap hoc) lam natvi 8a tut 0,936 -> 0,664 vi dong 'may mot doan' sai trong tep doi
giong AI tang 2 -> 14. natvi chi de bao cao -> can thuoc RIENG cua P5 de chon cau hinh: bo vcmulti (freevc24, openvoice_v2;
P5 tu sinh, khong ban nao hoc) cham bang trong so tung fold (cham_bo_moi.py).
Cach do = cung nguong voi cong_cu_chua_thay.py (FA 0,25 % tren tep that natvi / naten khong VSS, fold khac, diem lam muot 25 khung):
tep VC bi bao nham = max diem lam muot >= nguong. In theo ngon ngu x cong cu x kieu (ca tep / mot doan); kem natvi doi giong AI (tham khao).
  .venv/bin/python experts/P5/phan_tich/vc_bao_sai.py <oof_e6_*.pkl trong e6_l4> [--bo vcmulti] [--fa 0.0025]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402


def mav(p, k=25):
    return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else p


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("oof"); ap.add_argument("--bo", default="vcmulti"); ap.add_argument("--fa", type=float, default=0.0025); ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--tp", nargs="?", const="", default=None, help="diem tuong phan cho phan doan: --tp hoac --tp eps,qq,lam")
    a = ap.parse_args()
    it = json.load(open(os.path.join(E6D, a.oof.replace("oof_", "items_").replace(".pkl", ".json"))))
    O = pickle.load(open(os.path.join(E6D, a.oof), "rb"))
    meta = {}
    for s in ("natvi", "naten") + tuple(filter(None, a.bo.split(","))):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in it:
                meta[e["id"]] = dict(e["meta"], _kind=e.get("kind"))
    S = {i: mav(np.asarray(O[i], np.float32)[:, 0], a.k) for i in it if i in O}
    if a.tp is not None:                             # 07/12: diem tuong phan (e3_moi/tuong_phan.py) cho phan DOAN
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e3_moi")); import tuong_phan as TPM
        f_tp = TPM.tu_chuoi(a.tp); S_goc = S; S = {i: f_tp(v) for i, v in S.items()}
    real = defaultdict(list)
    for i, v in it.items():
        if v["set"] in ("v6natvi", "v6naten") and i in meta and not meta[i].get("level2") and i in S and str(meta[i].get("source")) != "vss":
            real[(v["lang"], v["fold"])].append(S[i].max())
    thr = {(lg, f): float(np.quantile(sum((x for (l2, g), x in real.items() if l2 == lg and g != f), []), 1 - a.fa)) for lg in ("vi", "en") for f in range(5)}
    R = defaultdict(list)
    for i, v in it.items():
        if i not in S or i not in meta:
            continue
        m = meta[i]; ed = [e for e in m.get("edits", []) if str(e.get("level2") or "").startswith("02_giong")]
        if not ed or any(e.get("level2") == "03_chen_giong_may" for e in m.get("edits", [])):
            continue
        if v["set"] in ("v6natvi", "v6naten"):
            if m["_kind"] != "doi_giong_ai":
                continue
            khoa = (v["set"] + " (tham khao)", v["lang"], str(ed[0].get("family") or "?"), "ca tep")
        else:
            khoa = (v["set"], v["lang"], str(ed[0].get("engine") or "?"), "ca tep" if ed[0].get("kind") == "global" else "mot doan")
        R[khoa].append(bool(S[i].max() >= thr[(v["lang"], v["fold"])]))
    print(f"# {a.oof} · FA {a.fa} · tep doi giong AI bi dau giong may bao nham (cang thap cang tot)\n")
    print("| bo | ngon ngu | cong cu | kieu | n | bao nham |\n|---|---|---|---|---|---|")
    for k in sorted(R):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(R[k])} | {np.mean(R[k]):.3f} |")
    for s in sorted({k[0] for k in R}):
        x = sum((R[k] for k in R if k[0] == s), [])
        print(f"| {s} | TAT CA | | | {len(x)} | {np.mean(x):.3f} |")


if __name__ == "__main__":
    main()
