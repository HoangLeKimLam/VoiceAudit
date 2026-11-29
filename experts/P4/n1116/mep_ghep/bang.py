# -*- coding: utf-8 -*-
"""mep_ghep: bang thuoc cuoi tu cache tc.py (cache/n1113_thuoc_cuoi/cuoi_<bound>.json) + cong dat truoc (BAO_mep_ghep §0), so TR3.
  python experts/P4/n1116/mep_ghep/bang.py --arms TR3=gt_p4_tr3_{s}_ns005 MEPD=gt_p4_mepd_{s}_ns005 ... --cong MEPD --md experts/P4/dem/N1116_MEP.md"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
COT = (("11g", "vi"), ("7a", "vi"), ("7b", "vi"), ("10g", "vi"), ("vg", "vi"), ("11g", "en"), ("7a", "en"), ("10g", "en"))


def cong(R: dict, nm: str, ref: str = "TR3") -> list:
    g = lambda a, k, lg: np.array([R[(a, s)][lg][k] for s in SEEDS])  # noqa: E731
    d11 = g(nm, "11g", "vi") - g(ref, "11g", "vi")
    ok = [("11g vi TB ≥ +0,01", d11.mean() >= 0.01, f"{d11.mean():+.4f}"),
          ("≥ 2/3 seed 11g vi tăng", (d11 > 0).sum() >= 2, f"{(d11 > 0).sum()}/3"),
          ("7a vi TB không giảm > 0,005", (g(nm, "7a", "vi") - g(ref, "7a", "vi")).mean() >= -0.005, f"{(g(nm, '7a', 'vi') - g(ref, '7a', 'vi')).mean():+.4f}"),
          ("10g vi TB không giảm", (g(nm, "10g", "vi") - g(ref, "10g", "vi")).mean() >= -1e-9, f"{(g(nm, '10g', 'vi') - g(ref, '10g', 'vi')).mean():+.4f}"),
          ("vg vi ≤ +1", g(nm, "vg", "vi").sum() - g(ref, "vg", "vi").sum() <= 1, f"{g(nm, 'vg', 'vi').sum() - g(ref, 'vg', 'vi').sum():+.0f}"),
          ("11g en TB không giảm > 0,005", (g(nm, "11g", "en") - g(ref, "11g", "en")).mean() >= -0.005, f"{(g(nm, '11g', 'en') - g(ref, '11g', 'en')).mean():+.4f}")]
    return [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + [f"⇒ **{nm}: {'QUA' if all(o for _, o, _ in ok) else 'TRƯỢT'}**"]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--cong", nargs="*", default=[])
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    arms = [x.split("=", 1) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(CD, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L = ["# N1116 MEP — mep_ghep: đỉnh phụ mép kia trên cột ghép (thước cuối: higher + tách xoá, A2X @ 0,5 %, vi = (b) không VSS, en = naten)", "",
         "| bản | " + " | ".join(f"{k} {lg}" for k, lg in COT) + " | 11g vi theo seed | 7a vi theo seed | 10g vi theo seed |", "|---|" + "---|" * (len(COT) + 3)]
    for nm, _ in arms:
        cells = []
        for k, lg in COT:
            xs = [R[(nm, s)][lg][k] for s in SEEDS]
            cells.append(f"{np.sum(xs):.0f}" if k == "vg" else f"{np.mean(xs):.4f}")
        ps = lambda k: " / ".join(f"{R[(nm, s)]['vi'][k]:.3f}" for s in SEEDS)  # noqa: E731
        L.append(f"| {nm} | " + " | ".join(cells) + f" | {ps('11g')} | {ps('7a')} | {ps('10g')} |")
    L += ["", "vg = tổng 3 seed số tệp thật (b) có dòng ghép.", ""]
    for nm in a.cong:
        L += [f"**Cổng (đặt trước, BAO_mep_ghep §0) — {nm} so TR3:**", ""] + cong(R, nm) + [""]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
