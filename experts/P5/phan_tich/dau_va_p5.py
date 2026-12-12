# -*- coding: utf-8 -*-
"""P5 · 10/12: kiem dau ca tep tren BO P5 (bat tep may ca tep theo vai cong cu + vu oan tren tep that P5 vivos / libri), nguong FA 0,25 % tu tep that natvi / naten fold khac. Chay tu goc kho:
  .venv/bin/python experts/P5/phan_tich/dau_va_p5.py <ten> [...]      (doc e3_moi/heads_e3m_<ten>.pkl + oof_e3m_<ten>.pkl)"""
import json, pickle, sys, collections, numpy as np
sys.path.insert(0, ".")
from v6.data import lockbox as LB
E3 = "experts/P5/e3_moi"; FA = 0.0025
it = json.load(open("experts/P5/e6_l4/items_e6_h2.json")); held = set(LB.heldout_engines())
META = {}
for s in ("natvi", "naten", "ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en", "p5_tts_truot", "p5_vivos_that", "p5_libri_that", "p5tts4_en"):
    try:
        for e in json.load(open(f"data_labels/v6/{s}/manifest.json", encoding="utf-8")):
            META[e["id"]] = (s, e["meta"])
    except FileNotFoundError:
        pass
def mav(p, k=25): return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else np.full(len(p), p.mean())
for tag in sys.argv[1:]:
    H = pickle.load(open(f"{E3}/heads_e3m_{tag}.pkl", "rb")); hd = dict(zip(H["ids"], H["P"][:, 1].astype(float)))
    O = pickle.load(open(f"{E3}/oof_e3m_{tag}.pkl", "rb"))
    mx = {i: float(np.max(O[i])) for i in hd if i in O}
    real = collections.defaultdict(list)
    for i in hd:
        if i in META and i in it and META[i][0] in ("natvi", "naten") and not META[i][1].get("level2") and str(META[i][1].get("source")) != "vss":
            real[(it[i]["lang"], it[i]["fold"])].append(i)
    def thr(sc, lg, f): return float(np.quantile([sc[i] for (l2, g), x in real.items() if l2 == lg and g != f for i in x], 1 - FA))
    T = {(lg, f): (thr(hd, lg, f), thr(mx, lg, f)) for lg in ("vi", "en") for f in range(5)}
    R = collections.defaultdict(list)
    for i, (s, m) in META.items():
        if i not in hd or i not in it or s in ("natvi", "naten"): continue
        lg, f = it[i]["lang"], it[i]["fold"]; th, tm = T[(lg, f)]
        eds = m.get("edits") or []
        if s in ("p5_vivos_that", "p5_libri_that") or (not m.get("level2") and not eds):
            R[(lg, "THAT P5 vu oan: dau ca tep")].append(hd[i] >= th); R[(lg, "THAT P5 vu oan: hop (dau HOAC khung)")].append(hd[i] >= th or mx[i] >= tm)
            continue
        if any(e.get("level2") == "03_chen_giong_may" and e.get("kind") == "global" for e in eds):
            eng = {str(x).lower() for x in LB.engines_of(m)}
            vai = "chua thay " + "/".join(sorted(eng & held)) if eng & held else ("kokoro (giu kin)" if "kokoro" in eng else "da hoc")
            R[(lg, "MAY CA TEP bat: " + vai)].append(hd[i] >= th)
    print(f"== {tag}")
    for k in sorted(R):
        print(f"  {k[0]} | {k[1]:42s} | n {len(R[k]):5d} | {np.mean(R[k]):.4f}")
