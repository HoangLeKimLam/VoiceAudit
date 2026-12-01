# -*- coding: utf-8 -*-
"""P5 · do kenh khung giong may tren 3 bo moi (ttsmulti_vi / ttsmulti_en / p5_vivos_that), diem OOF theo fold nguoi.
Lam muot nhu lam_muot (trung binh truot 25 khung). Nguong theo ngon ngu = phan vi (1 - --fa) cua DIEM LON NHAT tep THAT tu nhien
(natvi / naten, nhan 01) o cac fold KHAC fold cua tep (cung quy tac ghep_thu / fuse9: nguong fold k chi tu tep that fold != k).
  bat doan   : diem lon nhat TRONG vung may >= nguong (may_chen / may_thay)
  sai cho    : co khung >= nguong NGOAI vung may (+-0,5 s) trong tep ghep
  ca tep     : phan vi 90 % diem >= nguong (may_ca_file)
  vu oan VIVOS: tep that VIVOS co diem lon nhat >= nguong
  .venv/bin/python experts/P5/e3_moi/do_moi.py [--tag e3] [--fa 0.0025]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2_tuongphan"))
import numpy as np  # noqa: E402

from train import mav  # noqa: E402  (experts/P5/e2_tuongphan/train.py)
from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402

DT, TOL = 0.02, 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e3")
    ap.add_argument("--fa", type=float, default=0.0025)
    ap.add_argument("--suf", default="", help="hau to bien the, vd _e4 -> oof_e3_e4.pkl / oof_e3_moi_e4.pkl")
    a = ap.parse_args()
    old = pickle.load(open(os.path.join(HERE, f"oof_{a.tag}{a.suf}.pkl"), "rb"))
    new = pickle.load(open(os.path.join(HERE, f"oof_{a.tag}_moi{a.suf}.pkl"), "rb"))
    items = D.load_items(keep=("level2", "lang", "person", "speaker"))
    sm = lambda p: mav(p[:, 0].astype(np.float32), 25)  # noqa: E731
    real = defaultdict(list)                       # (lang, fold) -> diem lon nhat tep that
    for i, it in items.items():
        if it["set"] in ("v6natvi", "v6naten") and it["real"] and i in old:
            lg = "en" if it["set"] == "v6naten" else "vi"
            real[(lg, it["fold"])].append(float(sm(old[i]).max()))
    thr = {(lg, f): float(np.quantile(sum((v for (l2, g), v in real.items() if l2 == lg and g != f), []), 1 - a.fa))
           for lg in ("vi", "en") for f in range(5)}
    print("nguong", {k: round(v, 3) for k, v in sorted(thr.items())})
    held = LB.heldout_engines()
    R = defaultdict(lambda: defaultdict(list))
    for s, lg in (("ttsmulti_vi", "vi"), ("ttsmulti_en", "en"), ("p5_vivos_that", "vi")):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] not in new:
                continue
            m = e["meta"]
            q = sm(new[e["id"]])
            t = thr[(lg, D.person_fold(m))]
            if s == "p5_vivos_that":
                R[("vi", "VIVOS that", "-")]["vu_oan"].append(q.max() >= t)
                continue
            ed = m["edits"][0]
            eng = ed["engine"] + (" *" if ed["engine"] in held or LB.heldout_role(m) else "")
            op = ed["op"]
            key = (lg, eng, op)
            if op == "may_ca_file":
                R[key]["bat"].append(np.quantile(q, 0.9) >= t)
                continue
            tt = (np.arange(len(q)) + 0.5) * DT
            inn = (tt >= ed["start"]) & (tt <= ed["end"])
            out = (tt < ed["start"] - TOL) | (tt > ed["end"] + TOL)
            R[key]["bat"].append(inn.any() and q[inn].max() >= t)
            R[key]["sai_cho"].append(out.any() and q[out].max() >= t)
    print(f"\n| ngon ngu | cong cu (* = chua thay) | thao tac | n | bat | sai cho / vu oan |\n|---|---|---|---|---|---|")
    agg = defaultdict(lambda: defaultdict(list))
    for (lg, eng, op), d in sorted(R.items()):
        n = len(d.get("bat") or d.get("vu_oan"))
        b = f"{np.mean(d['bat']):.2f}" if d.get("bat") else "-"
        f = f"{np.mean(d['sai_cho']):.2f}" if d.get("sai_cho") else (f"{np.mean(d['vu_oan']):.3f}" if d.get("vu_oan") else "-")
        print(f"| {lg} | {eng} | {op} | {n} | {b} | {f} |")
        g = (lg, "chua thay" if eng.endswith("*") else "da hoc", "ca tep" if op == "may_ca_file" else "doan")
        agg[g]["bat"] += d.get("bat", [])
    print("\n| ngon ngu | cong cu | loai | n | bat |\n|---|---|---|---|---|")
    for g, d in sorted(agg.items()):
        if d["bat"]:
            print(f"| {g[0]} | {g[1]} | {g[2]} | {len(d['bat'])} | {np.mean(d['bat']):.2f} |")


if __name__ == "__main__":
    main()
