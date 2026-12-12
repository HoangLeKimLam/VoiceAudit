# -*- coding: utf-8 -*-
"""P5 · 07/12: CHON tham so diem tuong phan (e3_moi/tuong_phan.py) tren BO CUA P5, co kiem soat bao nham.
Diem tuong phan = logit(diem lam muot) - lam * nen tep (phan vi qq), san xac suat eps; them SAN TUYET DOI ta: khung co diem lam muot < ta -> 0
(doan nho len tren nen sach nhung dinh qua thap = sua khong phai may: ghep giong that, nhieu cuc bo -> khong duoc thanh dong may).
Cot CHON (bo P5): bat doan cong cu DA HOC vi / en (cang cao cang tot) · bao nham tren am ban kho p5_sua02b (sua 02, chi cham) va vcmulti
(doi giong AI), p5_ghep_that (ghep giong that song sinh voi doan may - du_lieu/ghep_that.py) (cang thap cang tot). Cot BAO CAO (khong dung de chon): cong cu chua thay, natvi (doan may, tep sua khong phai may, doi giong AI).
Nguong = FA 0,25 % tren tep that natvi / naten khong VSS, fold khac (nhu cong_cu_chua_thay.py).
  .venv/bin/python experts/P5/phan_tich/chon_tuong_phan.py <ten luot co _s3, vd t4wTs_s3> [<ten luot 2> ...]"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.data import lockbox as LB  # noqa: E402

FA = 0.0025
BO = ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en", "vcmulti", "p5_sua02b", "p5_ghep_that")
COT = ["HOC en", "HOC vi", "BN ghep that", "BN sua02b", "BN vcmulti", "vieneu vi", "vieneu en", "kokoro", "styletts2", "natvi doan", "BN natvi sua", "BN natvi VC"]


def mav(p, k=25):
    return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else p


def co_dong(s, t, a=None, b=None) -> bool:
    """Nhu thuoc (fusion.decode_regions): co DONG = khung lien tuc >= nguong, dai 0,4-8 s; a, b != None -> dong do phai chom len doan that [a, b] (giay)."""
    e = np.diff(np.r_[0, (s >= t).astype(np.int8), 0]); s0 = np.where(e == 1)[0]; e0 = np.where(e == -1)[0]
    ok = (e0 - s0 >= 20) & (e0 - s0 <= 400)
    if a is not None:
        ok &= (s0 * 0.02 < b) & (e0 * 0.02 > a)
    return bool(ok.any())


def main() -> None:
    chi_goc = "--chi-goc" in sys.argv; runs = [a for a in sys.argv[1:] if not a.startswith("--")]
    held = set(LB.heldout_engines())
    MAN = {s: json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")) for s in BO}
    V = {"goc": None}
    for eps in (() if chi_goc else (1e-3, 1e-4)):
        for qq in (0.25, 0.5):
            for lam in (0.15, 0.3, 0.5, 1.0):
                for ta in (0.0, 0.3):
                    V[f"eps{eps:g} q{qq} lam{lam} ta{ta}"] = (eps, qq, lam, ta)
    T = defaultdict(dict)
    for run in runs:
        it = json.load(open(os.path.join(E6D, f"items_e6_{run}.json"))); O = pickle.load(open(os.path.join(E6D, f"oof_e6_{run}.pkl"), "rb"))
        ids, nh_seg, nh_file, real = [], [], [], defaultdict(list)
        for s, M in MAN.items():
            for e in M:
                i = e["id"]
                if i not in it or i not in O:
                    continue
                m, v = e["meta"], it[i]; nat = v["set"] in ("v6natvi", "v6naten")
                if nat and str(m.get("source")) == "vss":
                    continue
                eds = m.get("edits", []); may = [x for x in eds if x.get("level2") == "03_chen_giong_may"]
                if nat and not m.get("level2"):
                    real[(v["lang"], v["fold"])].append(len(ids)); ids.append(i); nh_seg.append(None); nh_file.append(None)
                elif may and not any(x.get("kind") == "global" or x.get("start") is None for x in may):
                    eng = {str(x).lower() for x in LB.engines_of(m)}
                    nh = "natvi doan" if v["set"] == "v6natvi" else None if nat else ("vieneu " + v["lang"]) if "vieneu" in eng \
                        else "styletts2" if "styletts2" in eng else "kokoro" if not v.get("train", True) else "HOC " + v["lang"]
                    if nh:
                        ids.append(i); nh_seg.append((nh, [(float(x["start"]), float(x["end"])) for x in may])); nh_file.append(None)
                elif not may:
                    nh = "BN vcmulti" if s == "vcmulti" else "BN sua02b" if s == "p5_sua02b" else "BN ghep that" if s == "p5_ghep_that" else "BN natvi VC" if (v["set"] == "v6natvi" and e.get("kind") == "doi_giong_ai") \
                        else "BN natvi sua" if v["set"] == "v6natvi" else None
                    if nh:
                        ids.append(i); nh_seg.append(None); nh_file.append(nh)
        Q = [mav(np.asarray(O[i], np.float32)[:, 0]).astype(np.float64) for i in ids]
        lang = [it[i]["lang"] for i in ids]; fold = [it[i]["fold"] for i in ids]
        Z = {eps: [np.log(np.clip(q, eps, 1 - eps) / (1 - np.clip(q, eps, 1 - eps))) for q in Q] for eps in (1e-3, 1e-4)}
        B = {(eps, qq): np.array([np.quantile(z, qq) if len(z) else 0.0 for z in Z[eps]]) for eps in Z for qq in (0.25, 0.5)}
        for ten, par in V.items():
            if par is None:
                S = Q
            else:
                eps, qq, lam, ta = par; b = B[(eps, qq)]
                S = [np.where(q >= ta, z - lam * b[j], -1e9) if ta > 0 else z - lam * b[j] for j, (q, z) in enumerate(zip(Q, Z[eps]))]
            mx = np.array([s.max() if len(s) else -1e9 for s in S])
            thr = {(lg, f): float(np.quantile(np.concatenate([mx[x] for (l2, g), x in real.items() if l2 == lg and g != f]), 1 - FA)) for lg in ("vi", "en") for f in range(5)}
            c = defaultdict(list)
            for j in range(len(ids)):
                t = thr[(lang[j], fold[j])]
                if nh_seg[j]:
                    nh, eds = nh_seg[j]; s = S[j]
                    for a, b2 in eds:
                        c[nh].append(mx[j] >= t and co_dong(s, t, a, b2))
                elif nh_file[j]:
                    c[nh_file[j]].append(mx[j] >= t and co_dong(S[j], t))
            for nh, x in c.items():
                T[ten][(run, nh)] = (float(np.mean(x)), len(x))
        print(f"  xong {run}: {len(ids)} tep", file=sys.stderr, flush=True)
    if chi_goc:                                                    # moi luot mot dong (so cac ban hau xu ly khac nhau, vd kiem_chung.py)
        print("| luot | " + " | ".join(COT) + " |\n|---|" + "---|" * len(COT))
        for o in runs:
            print(f"| {o} | " + " | ".join(f"{T['goc'][(o, n)][0]:.3f}" if (o, n) in T["goc"] else "-" for n in COT) + " |")
        return
    print("gia tri = TB qua cac luot (" + ", ".join(runs) + ") · BN = bao nham (cang thap cang tot) · 5 cot dau de CHON, cac cot sau chi de BAO CAO; bat / bao nham tinh theo DONG 0,4-8 s nhu thuoc\n")
    print("| bien doi | " + " | ".join(COT) + " | diem chon |\n|---|" + "---|" * (len(COT) + 1))
    g = {n: np.mean([T["goc"][(o, n)][0] for o in runs if (o, n) in T["goc"]]) if any((o, n) in T["goc"] for o in runs) else float("nan") for n in COT}
    rows = []
    for ten in V:
        r = {n: (np.mean([T[ten][(o, n)][0] for o in runs if (o, n) in T[ten]]) if any((o, n) in T[ten] for o in runs) else float("nan")) for n in COT}
        # diem chon: tang bat doan da hoc (vi + en) tru phan bao nham TANG so voi goc (am ban kho + doi giong), chi tinh tren bo P5
        dc = (r["HOC en"] - g["HOC en"]) + (r["HOC vi"] - g["HOC vi"]) - 2 * max(0.0, np.nan_to_num(r["BN sua02b"] - g["BN sua02b"])) - 2 * max(0.0, np.nan_to_num(r["BN vcmulti"] - g["BN vcmulti"])) \
            - 2 * max(0.0, np.nan_to_num(r["BN ghep that"] - g["BN ghep that"]))
        rows.append((dc, ten, r))
    for dc, ten, r in [x for x in rows if x[1] == "goc"] + sorted((x for x in rows if x[1] != "goc"), key=lambda x: -x[0])[:24]:
        print(f"| {ten} | " + " | ".join(f"{r[n]:.3f}" for n in COT) + f" | {dc:+.3f} |")


if __name__ == "__main__":
    main()
