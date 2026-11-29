# -*- coding: utf-8 -*-
"""Backup dinh nghia nhom vang (CONTEXT #243 / #245): do BAN NOP REF (zipwh vi / W en / X0 xoa) tren p4_vangtruoc — vang co SAN truoc khi sua
(tep that da vang roi moi ghep / xoa; tep that da vang lam doi chung vu oan). Dung lai ham cua r3 (ap_tep, hang_so, cham thanh vien), chi doi
bo / thu muc cache. Nguong: DK.nguong tu tep that tu nhien (nhu bang dieu kien r3). Muc goc de so: % bat dung cua REF tren tep sua natvi / naten goc
cung ngon ngu / thao tac.
  ung  (CPU) -> cache/n1112_vang_truoc/ung.pkl ;  suy (GPU) -> suy_p4_vangtruoc.npz ;  cham (CPU) -> experts/P4/dem/N1112_VANG_TRUOC.md"""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys
import types

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1112.r3_dieukien import r3  # noqa: E402

BO = "p4_vangtruoc"
r3.BOS = (BO,)
r3.CD = os.path.join(C.P4, "cache", "n1112_vang_truoc")


def cham(md: str) -> None:
    from experts.P4 import do_dieu_kien as DK
    items = C.items_nat(); T = r3.nap_tu_nhien()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    goc_sua = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and not it["real"] and it["meta"].get("source") != "vss"]
    tab = pickle.load(open(os.path.join(r3.CD, "ung.pkl"), "rb"))
    S = {m: np.full(len(tab["id"]), np.nan) for m in r3.MEMS}
    z = np.load(os.path.join(r3.CD, f"suy_{BO}.npz"))
    for m in r3.MEMS:
        S[m][z["idx"]] = z[m]
    diem = r3._diem_dk(tab, S)
    A = collections.defaultdict(lambda: np.zeros(2, int)); G = collections.defaultdict(lambda: np.zeros(2, int)); VO = collections.defaultdict(lambda: np.zeros(2, int))
    for nen in r3.NENS:
        g0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")); g1 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
        M = {i: np.stack([np.asarray(g0[i], np.float32)[:, 0], np.asarray(g1[i], np.float32)[:, 1]], 1) for i in g0}
        TH = DK.nguong(M, real); CST = r3.hang_so(nen, "REF", T)
        for i in goc_sua:                                               # muc goc: tep sua tu nhien, cung nen
            if i not in M:
                continue
            it = items[i]; op = DK.op_of(it["kind"])
            if op == "that":
                continue
            k, _ = DK.cham_tep(M[i], TH[(it["meta"]["lang"], it["fold"])], it["meta"])
            if k is not None:
                G[(it["meta"]["lang"], op)] += (bool(k), 1)
        vc = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}_{BO}.pkl"), "rb"))
        for r in r3.man(BO):
            if r["id"] not in vc:
                continue
            lang, f, op = r["meta"]["lang"], C.D.person_fold(r["meta"]), DK.op_of(r["kind"])
            s = r3.ap_tep(vc[r["id"]], f, lang, CST, diem(r["id"]))
            k, b = DK.cham_tep(s, TH[(lang, f)], r["meta"])
            if op == "that":
                VO[lang] += (bool(b), 1)
            elif k is not None:
                A[(lang, op)] += (bool(k), 1)
        print(f"{nen} xong", flush=True)
    L = ["# N1112 — nhóm vang theo định nghĩa «vang có sẵn TRƯỚC khi sửa» (p4_vangtruoc), bản nộp REF, gộp 3 seed nền @ 0,5 %/kênh", "",
         "Mức gốc = % bắt đúng của REF trên tệp sửa natvi / naten gốc (không VSS) cùng ngôn ngữ / thao tác, cùng ngưỡng. So với bảng «vang áp SAU khi sửa» ở N1112_R3_DIEUKIEN.md.", "",
         "| lang | thao tác | bắt / n (vang trước) | % | mức gốc % | × | ≥ 0,6? |", "|---|---|---|---|---|---|---|"]
    for (lang, op), (k, n) in sorted(A.items()):
        g = G[(lang, op)]; pg = g[0] / max(g[1], 1); p = k / max(n, 1)
        L.append(f"| {lang} | {op} | {k} / {n} | {100 * p:.0f} | {100 * pg:.0f} | {p / max(pg, 1e-9):.2f} | {'✅' if p / max(pg, 1e-9) >= 0.6 else '❌'} |")
    L += ["", "**Vu oan trên tệp thật đã vang (hợp kênh 03):** " + " · ".join(f"{lg} {v[0]} / {v[1]}" for lg, v in sorted(VO.items())),
          "", "Ghi chú: bộ nhỏ (206 tệp, vi 57 / en 149), mỗi ô 9–42 tệp × 3 seed ⇒ KTC rộng; RT60 theo `meta.rt60` của bộ."]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["ung", "suy", "cham"]); ap.add_argument("--md", default="experts/P4/dem/N1112_VANG_TRUOC.md")
    a = ap.parse_args()
    os.makedirs(r3.CD, exist_ok=True)
    if a.buoc == "ung":
        r3.ung(a)
    elif a.buoc == "suy":
        r3.suy(types.SimpleNamespace(kiem=False, bo=[BO], lim=0))
    else:
        cham(a.md)
