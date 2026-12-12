# -*- coding: utf-8 -*-
"""06/12 A3O buoc 4 (chep tu a3k/du.py, chi doi ten + cong G2): luoi cuc bo voi bo gia thuyet MOI tren nen DU. CHAY TRONG CAY VA_i8du (job chep file nay vao cay bang sed, qua mt.sh).
Luat GIU NGUYEN MULCQG (cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1; nguong ghep / bound nen nhu luoi_du), CHI DOI NGUON z:
  vi: cache/n1206_luoimuk/all.pkl  (4 gia thuyet cu n1205_luoimu + AAC 44,1k/1024 ban chot)           -> oof h6w6b2m3mulcqk_<s>,  bound gt_p4_w6b2m3mulcqk_<s>_ns005
  en: cache/n1206_luoimuke/all.pkl (CHI Vorbis 16k/512 gap mod 128, moi tep naten goc)              -> oof h6w6b2m3mulcqke_<s>, bound gt_p4_w6b2m3mulcqke_<s>_ns005
  Z0 theo fold = p99 z cuc bo tai ung vien tep THAT fold khac CUA CHINH cache do (vi rieng, en rieng).
  dung --lg L | dem | a1r --lg L --s S | bao --lg L [--dem LOG] | so_en"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = os.getcwd()                                                  # job cd vao cay (mt.sh) truoc khi goi
for p in ("experts/P4/n1205/luoi_codec", ""):
    sys.path.insert(0, os.path.join(KHO, p))
import cuc_bo as CB  # noqa: E402
import luoi_du as LD  # noqa: E402
from experts.P4 import common as C  # noqa: E402

S3 = CB.SEEDS
TAG = {"vi": "mulcqo", "en": "mulcqke"}
CACHE = {"vi": "n1206_luoimuo", "en": "n1206_luoimuke"}
NEN, MQG = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005"
RA = {lg: "gt_p4_w6b2m3" + t + "_{s}_ns005" for lg, t in TAG.items()}
GM, TC = LD.GM, LD.TC


def nap(lg: str) -> dict:
    return {i: [{"hop": h, "z": z} for _, _, h, z in hs] for i, hs in pickle.load(open(os.path.join(C.P4, "cache", CACHE[lg], "all.pkl"), "rb")).items()}


def dung(a) -> None:
    CB.MU = True; CB.nap_luoi = lambda: nap(a.lg); CB.nguong_ghep = LD.nguong_ghep
    goc = C.save_oof; C.save_oof = lambda n, d: goc(n.replace("mulcqg", TAG[a.lg]), d)        # cuc_bo.dung dat ten theo co; chi doi hau to
    CB.dung(argparse.Namespace(lam=1.0, z0q=0.99, loai=False, bo_ghep=True))


def dem(a) -> None:
    CB.MU = True; CB.nap_luoi = lambda: nap("vi")
    CB.dem(argparse.Namespace(bound=[b.format(s=s) for s in S3 for b in (NEN, MQG, RA["vi"])]))


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    b = RA[a.lg]; gmh.bnd = lambda s: b.format(s=s); gmh.CD = os.path.join(GM, TAG[a.lg])
    print("A1R ->", GH.hoc(b.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def bao(a) -> None:
    import re
    lg = a.lg; L = [f"## Kết quả {lg} (tự sinh, `a3o/du.py bao --lg {lg}`)", ""]
    nap_j = lambda d, nh: [json.load(open(os.path.join(d, f"cuoi_{nh}_{s}.json"))) for s in S3]  # noqa: E731
    arms = {"nền DU": {"A2X": [json.load(open(os.path.join(TC, f"cuoi_{NEN.format(s=s)}.json"))) for s in S3], "A2X + A1R": nap_j(GM, "A1R")},
            "MULCQG DU": {"A2X": [json.load(open(os.path.join(TC, f"cuoi_{MQG.format(s=s)}.json"))) for s in S3], "A2X + A1R": nap_j(os.path.join(GM, "mulcqg"), "A1R")},
            TAG[lg].upper(): {"A2X": [json.load(open(os.path.join(TC, f"cuoi_{RA[lg].format(s=s)}.json"))) for s in S3],
                              "A2X + A1R": nap_j(os.path.join(GM, TAG[lg]), "A1R")}}
    m = lambda arm, nh, l, k: float(np.mean([r[l][k] for r in arms[arm][nh]]))  # noqa: E731
    vu = lambda arm, nh, l: sum(r[l]["vg"] + r[l]["v03"] for r in arms[arm][nh])  # noqa: E731
    for nh in ("A2X", "A2X + A1R"):
        L += [f"Thước cuối, giải mã {nh}, TB 3 nền (Δ theo nền so nền DU):", "", "| lg | chỉ số | nền DU | MULCQG DU | " + TAG[lg].upper() + " | Δ so nền | Δ theo nền |", "|---|---|---|---|---|---|---|"]
        for l2 in ("vi", "en"):
            for k in ("7a", "7b", "10g", "10x", "11g", "4"):
                x = np.array([r[l2][k] for r in arms["nền DU"][nh]]); y = np.array([r[l2][k] for r in arms[TAG[lg].upper()][nh]])
                L.append(f"| {l2} | {k} | {x.mean():.4f} | {m('MULCQG DU', nh, l2, k):.4f} | {y.mean():.4f} | {y.mean() - x.mean():+.4f} | {' / '.join(f'{d:+.3f}' for d in y - x)} |")
            for k in ("vg", "v03"):
                L.append(f"| {l2} | {k} (tổng 3 nền) | {sum(r[l2][k] for r in arms['nền DU'][nh])} | {sum(r[l2][k] for r in arms['MULCQG DU'][nh])} | "
                         f"{sum(r[l2][k] for r in arms[TAG[lg].upper()][nh])} | | {' / '.join(str(r[l2]['vg'] + r[l2]['v03']) for r in arms[TAG[lg].upper()][nh])} |")
        L.append("")
    nh, K = "A2X + A1R", TAG[lg].upper()
    if lg == "vi":
        D = {}
        for ln in open(a.dem, encoding="utf-8"):
            mm = re.match(r"\| (gt_\S+) \| (\d+) / (\d+) \| (\d+) \| (\d+) \|", ln)
            if mm:
                D[mm.group(1)] = tuple(int(x) for x in mm.groups()[1:])
        bat = {k: np.mean([D[b.format(s=s)][0] for s in S3]) for k, b in (("nen", NEN), ("mqg", MQG), ("moi", RA["vi"]))}
        L.append("Mối xoá vi bắt (`cuc_bo.dem`, TB 3 nền): nền " + f"{bat['nen']:.1f}, MULCQG {bat['mqg']:.1f}, {K} {bat['moi']:.1f}; theo nền: "
                 + "; ".join(f"{s}: {D[NEN.format(s=s)][0]} / {D[MQG.format(s=s)][0]} / {D[RA['vi'].format(s=s)][0]}" for s in S3))
        g1 = vu(K, nh, "vi") <= vu("nền DU", nh, "vi") + 1
        g2 = m(K, nh, "vi", "7b") >= m("MULCQG DU", nh, "vi", "7b") + 0.015
        g3 = all(m(K, nh, "vi", k) >= m("nền DU", nh, "vi", k) - 0.005 for k in ("7a", "10g"))
        L += ["", "**Cổng nhận vi (đặt trước, BAO_A3O.md; A2X + A1R, TB 3 nền):**", "",
              f"- G1 tệp thật vi bị báo (vg + v03, tổng 3 nền) {vu(K, nh, 'vi')} ≤ nền {vu('nền DU', nh, 'vi')} + 1: {'ĐẠT' if g1 else 'TRƯỢT'}",
              f"- G2 7b vi {m(K, nh, 'vi', '7b'):.4f} ≥ MULCQG {m('MULCQG DU', nh, 'vi', '7b'):.4f} + 0,015 (mối xoá vi bắt {bat['moi']:.1f}, MULCQG {bat['mqg']:.1f}, chỉ báo): {'ĐẠT' if g2 else 'TRƯỢT'}",
              f"- G3 7a vi {m(K, nh, 'vi', '7a'):.4f} / 10g vi {m(K, nh, 'vi', '10g'):.4f} ≥ nền {m('nền DU', nh, 'vi', '7a'):.4f} / {m('nền DU', nh, 'vi', '10g'):.4f} − 0,005: {'ĐẠT' if g3 else 'TRƯỢT'}",
              "", f"⇒ **{K} vi: {'QUA' if g1 and g2 and g3 else 'TRƯỢT'}**", ""]
    else:
        g1 = vu(K, nh, "en") <= vu("nền DU", nh, "en") + 1
        g2 = m(K, nh, "en", "10x") >= m("nền DU", nh, "en", "10x") + 0.02 and m(K, nh, "en", "7b") >= m("nền DU", nh, "en", "7b") - 0.005
        g3 = all(m(K, nh, "en", k) >= m("nền DU", nh, "en", k) - 0.005 for k in ("7a", "10g"))
        L += ["**Cổng nhận en (đặt trước, BAO_A3O.md; A2X + A1R, TB 3 nền):**", "",
              f"- G1 tệp thật en bị báo (vg + v03, tổng 3 nền) {vu(K, nh, 'en')} ≤ nền {vu('nền DU', nh, 'en')} + 1: {'ĐẠT' if g1 else 'TRƯỢT'}",
              f"- G2 10x en {m(K, nh, 'en', '10x'):.4f} ≥ nền {m('nền DU', nh, 'en', '10x'):.4f} + 0,02 VÀ 7b en {m(K, nh, 'en', '7b'):.4f} ≥ nền {m('nền DU', nh, 'en', '7b'):.4f} − 0,005: {'ĐẠT' if g2 else 'TRƯỢT'}",
              f"- G3 7a en {m(K, nh, 'en', '7a'):.4f} / 10g en {m(K, nh, 'en', '10g'):.4f} ≥ nền {m('nền DU', nh, 'en', '7a'):.4f} / {m('nền DU', nh, 'en', '10g'):.4f} − 0,005: {'ĐẠT' if g3 else 'TRƯỢT'}",
              "", f"⇒ **{K} en: {'QUA' if g1 and g2 and g3 else 'TRƯỢT'}**", ""]
    print("\n".join(L))


def so_en(a) -> None:
    """Req 10 phan P4 en (s5b.chi '10P4', thuoc cuoi A2X + A1R, nhu build.py so) — nen DU vs MULCQKE, TB 3 nen."""
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
    import on_dinh as OD
    import s5b
    for ten, b in (("nền DU", NEN), (TAG["en"].upper(), RA["en"])):
        v = []
        for s in S3:
            bb = b.format(s=s); o = OD.ghi_rec(bb, OD.za1(bb)); v.append(s5b.chi([o[0.005][i] for i in o["sets"]["en"]])["10P4"])
        print(f"| Req 10 phần P4 en | {ten} | {np.mean(v):.4f} | {' / '.join(f'{x:.4f}' for x in v)} |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "dem", "a1r", "bao", "so_en"]); ap.add_argument("--lg", default="vi")
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--dem")
    a = ap.parse_args(); {"dung": dung, "dem": dem, "a1r": a1r, "bao": bao, "so_en": so_en}[a.cmd](a)
