# -*- coding: utf-8 -*-
"""Ghep goi nop P3 v3 (OOF, H3) — chon tren OOF 5 fold theo nguoi noi (BAO_CAO_2211 muc 7):
  den      = post2( logit-TB( LightGBM st2 , TCN s4tb ) )            ca hai ngon ngu    (s4tb = TB 2 hat, hoc them p3nen + p3giong)
  voi      = vi: post_raw_mx( logit-TB(st2, s4tb) ) · en: giu nguyen p3_v2 (logit 0,7 st2 + 0,3 TCN s1, post2)
  nen      = B moi (LR tren vector gop, hoc them p3nen / p3giong / p3vc — train_heads_v3 --extra, tag h1), ca hai ngon ngu
  giong    = sigmoid( 0,5 logit p3_v2 (vi: 0,7 B + 0,3 A2; en: 0,15 h2 + 0,85 B2-DSP) + 0,5 logit B moi (h1) ) ca hai ngon ngu
             (h1 mot minh vuot gioi han vu oan vi 0,65-0,76 %; tron 50/50: vu oan 0,32 % vi / 0,5 % en, AUC VC that FreeVC 0,60-0,67 -> 0,94-0,96)
Tep khong co diem (kieu cua P4 / P5 khong co .wav) -> 0. Ra: experts/P3/p3_v3/oof_p3v3.pkl, heads_p3v3.pkl.
CLI: python experts/P3/p3_v3/compose_v3.py [--voi-seq s5tb --voi-lang vi en --tag thu]   (bien the: kenh voi dung TCN khac -> oof_p3v3_<tag>.pkl)"""
from __future__ import annotations

import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")


def lg(p):
    p = np.clip(np.asarray(p, np.float32), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voi-seq", default=None, help="vd s5tb: kenh voi = TB-logit(st2, TCN nay) cho cac ngon ngu --voi-lang")
    ap.add_argument("--voi-lang", nargs="+", default=["vi", "en"])
    ap.add_argument("--tag", default="")
    o = ap.parse_args()
    from post import post2, post_raw_mx
    from v6.boundary import detect as D
    items = D.load_items(keep=("lang",))
    lang = {i: ("en" if it["set"] == "v6naten" else "vi") for i, it in items.items()}
    base = pickle.load(open(os.path.join(CACHE, "boundary_oof_fuse1.pkl"), "rb"))
    h2 = pickle.load(open(os.path.join(CACHE, "heads2_h2.pkl"), "rb"))
    st2 = pickle.load(open(os.path.join(CACHE, "p3v2_raw_st2.pkl"), "rb"))
    s4 = pickle.load(open(os.path.join(CACHE, "p3v2_seq_s4tb.pkl"), "rb"))["frames"]
    v2 = pickle.load(open(os.path.join(os.path.dirname(HERE), "p3_v2", "oof_p3v2.pkl"), "rb"))
    hv2 = pickle.load(open(os.path.join(os.path.dirname(HERE), "p3_v2", "heads_p3v2.pkl"), "rb"))
    sv = pickle.load(open(os.path.join(CACHE, f"p3v2_seq_{o.voi_seq}.pkl"), "rb"))["frames"] if o.voi_seq else None
    H = pickle.load(open(os.path.join(CACHE, "p3v3_heads_h1.pkl"), "rb"))
    nen_new = {i: float(H["B"][n][0]) for n, i in enumerate(H["ids"])}
    giong_new = {i: float(H["B"][n][1]) for n, i in enumerate(H["ids"])}
    oof, miss = {}, 0
    for i, P in base.items():
        T = len(P)
        if i in st2 and i in s4:
            a, b = st2[i].astype(np.float32), s4[i].astype(np.float32)
            n = min(len(a), len(b))
            m = (1 / (1 + np.exp(-(0.5 * lg(a[:n]) + 0.5 * lg(b[:n]))))).astype(np.float32)
            den = post2(m[:, 0], 9, 9, 21, 0.5, 3)
            voi = post_raw_mx(m[:, 1], 9, 9) if lang.get(i) == "vi" else np.asarray(v2[i], np.float32)[:, 1]
            if sv is not None and lang.get(i) in o.voi_lang and i in sv:
                c = sv[i].astype(np.float32)
                k = min(len(a), len(c))
                mv = (1 / (1 + np.exp(-(0.5 * lg(a[:k, 1]) + 0.5 * lg(c[:k, 1]))))).astype(np.float32)
                voi = post_raw_mx(mv, 9, 9) if lang.get(i) == "vi" else post2(mv, 9, 9, 21, 0.5, 3)
        else:
            miss += 1
            den = voi = np.zeros(T, np.float32)
        fit = lambda v: np.r_[v[:T], np.full(max(0, T - len(v)), v[-1] if len(v) else 0.0)]          # noqa: E731
        oof[i] = np.stack([fit(den), fit(voi)], 1).astype(np.float16)
    heads = {}
    for n, i in enumerate(h2["ids"]):
        g = hv2.get(i)
        g2 = float(np.ravel(g)[1]) if g is not None else 0.0
        if g2 != 0.0 and i in giong_new:
            g2 = float(1 / (1 + np.exp(-(0.5 * lg(g2) + 0.5 * lg(giong_new[i])))))
        heads[i] = np.array([nen_new.get(i, 0.0), g2], np.float32)
    sfx = f"_{o.tag}" if o.tag else ""
    pickle.dump(oof, open(os.path.join(HERE, f"oof_p3v3{sfx}.pkl"), "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    pickle.dump(heads, open(os.path.join(HERE, f"heads_p3v3{sfx}.pkl"), "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> oof_p3v3{sfx}.pkl {len(oof)} (diem 0: {miss}) · heads_p3v3{sfx}.pkl {len(heads)} (nen moi: {sum(i in nen_new for i in heads)})")


if __name__ == "__main__":
    main()
