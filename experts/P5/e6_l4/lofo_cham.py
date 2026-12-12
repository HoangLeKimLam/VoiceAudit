# -*- coding: utf-8 -*-
"""P5 · Thuoc GIU LAI TUNG HO (30/11): ty le bat doan may cua MOT ho bo giai ma khi ho do KHONG co trong tap hoc
(oof_e6_lofo_<ho>.pkl) so voi khi co (oof goc). Nguong = phan vi (1 - FA) diem lon nhat (truot 25 khung) cua tep THAT
tu nhien natvi / naten o cac fold KHAC (nhu so_sanh.py). Tach muc che giau: 'nhe' = goc / trung_binh / vung (khong 'ky').
  python experts/P5/e6_l4/lofo_cham.py [--goc oof_e6_q3.pkl] [--fa 0.0025] ho1 ho2 ...  -> bang markdown"""
from __future__ import annotations

import argparse
import collections as C
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402

TTS = "03_chen_giong_may"
BO: set = set()   # 05/12 thuoc moi: --bo-nguon vss -> bo tep (that + sua) co meta.source nay khoi nguong lan cham
SETS = ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5_xu_ly", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")


def mav(x: np.ndarray, k: int = 25) -> np.ndarray:
    if len(x) <= k:
        return np.full(len(x), x.mean())
    c = np.cumsum(np.r_[0, x]); y = (c[k:] - c[:-k]) / k
    return np.r_[np.full(k // 2, y[0]), y, np.full(len(x) - len(y) - k // 2, y[-1])]


def ho_map() -> dict:
    E = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    return {k.lower(): v.get("family") for k, v in E.items() if isinstance(v, dict) and not k.startswith("_")}


def doan(meta_by_id: dict, HO: dict):
    """(id, lang, ho, start, end, tier) cho moi doan may (ca tep: start None)."""
    for i, (s, m) in meta_by_id.items():
        for x in m.get("edits", []):
            if x.get("level2") != TTS:
                continue
            hos = {HO.get(str(n).lower()) for n in LB.engines_of({"edits": [x]})} | {HO.get(str(n).lower()) for n in LB.engines_of({k: v for k, v in m.items() if k != "edits"})}
            hos.discard(None)
            tier = m.get("muc_che_giau") or x.get("muc_che_giau") or "goc"
            lang = m.get("lang") or ("en" if s == "naten" else "vi")
            for h in hos:
                yield i, lang, h, x.get("start"), x.get("end"), tier


def cham(O: dict, it: dict, meta_by_id: dict, HO: dict, fa: float, ho: str) -> dict:
    real = C.defaultdict(list)
    for i, (s, m) in meta_by_id.items():
        if s in ("natvi", "naten") and i in O and i in it and not m.get("edits") and not m.get("level2") and str(m.get("source")) not in BO:
            real[(it[i]["lang"], it[i]["fold"])].append(float(mav(O[i][:, 0].astype(np.float32)).max()))
    thr = {}
    for (lg, f) in real:
        pool = sum((v for (l2, g), v in real.items() if l2 == lg and g != f), [])
        thr[(lg, f)] = float(np.quantile(pool, 1 - fa))
    r = C.defaultdict(list)
    for i, lang, h, a, b, tier in doan(meta_by_id, HO):
        if h != ho or i not in O or i not in it or (lang, it[i]["fold"]) not in thr or str(meta_by_id[i][1].get("source")) in BO:
            continue
        p = mav(O[i][:, 0].astype(np.float32)); t = (np.arange(len(p)) + 0.5) * 0.02
        seg = p if a is None else p[(t >= a) & (t <= b)]
        if not len(seg):
            continue
        hit = float(seg.max()) >= thr[(lang, it[i]["fold"])]
        r[(lang, "tat_ca")].append(hit)
        r[(lang, "nhe" if tier != "ky" else "ky")].append(hit)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ho", nargs="+")
    ap.add_argument("--goc", default="oof_e6_q3.pkl", help="oof khi MOI ho deu duoc hoc")
    ap.add_argument("--items", default="items_e6_q3.json")
    ap.add_argument("--mau", default="oof_e6_lofo_{ho}.pkl", help="mau ten oof giu lai ho")
    ap.add_argument("--fa", type=float, default=0.0025)
    ap.add_argument("--bo-nguon", default="", help="vd vss (thuoc 04/12)")
    a = ap.parse_args()
    BO.update(filter(None, a.bo_nguon.split(",")))
    HO = ho_map()
    meta_by_id = {}
    for s in SETS:
        mp = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if os.path.exists(mp):
            for e in json.load(open(mp, encoding="utf-8")):
                meta_by_id[e["id"]] = (s, e["meta"])
    it = json.load(open(os.path.join(HERE, a.items)))
    G = pickle.load(open(os.path.join(HERE, a.goc), "rb"))
    print(f"FA = {a.fa} · bo nguon {sorted(BO) or 'khong'} · bat doan may cua ho khi ho do DA HOC (goc) vs GIU LAI (chua thay); 'nhe' = khong che giau ky\n")
    print("| ho | ngon ngu | n | da hoc | giu lai | tut | da hoc (nhe) | giu lai (nhe) |")
    print("|---|---|---|---|---|---|---|---|")
    tong = C.defaultdict(list)
    for ho in a.ho:
        p = os.path.join(HERE, a.mau.format(ho=ho))
        if not os.path.exists(p):
            print(f"| {ho} | - | - | (thieu {os.path.basename(p)}) | | | | |"); continue
        L = pickle.load(open(p, "rb"))
        rg, rl = cham(G, it, meta_by_id, HO, a.fa, ho), cham(L, it, meta_by_id, HO, a.fa, ho)
        for lang in ("vi", "en"):
            if not rg.get((lang, "tat_ca")):
                continue
            g, l = np.mean(rg[(lang, "tat_ca")]), np.mean(rl[(lang, "tat_ca")])
            gn = np.mean(rg[(lang, "nhe")]) if rg.get((lang, "nhe")) else float("nan")
            ln = np.mean(rl[(lang, "nhe")]) if rl.get((lang, "nhe")) else float("nan")
            tong[lang].append((g, l, gn, ln))
            print(f"| {ho} | {lang} | {len(rg[(lang, 'tat_ca')])} | {g:.3f} | {l:.3f} | {100 * (g - l):.0f} | {gn:.3f} | {ln:.3f} |")
    for lang, v in tong.items():
        v = np.array(v)
        print(f"| **TB {len(v)} ho** | {lang} | | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {100 * (v[:, 0] - v[:, 1]).mean():.0f} | {np.nanmean(v[:, 2]):.3f} | {np.nanmean(v[:, 3]):.3f} |")


if __name__ == "__main__":
    main()
