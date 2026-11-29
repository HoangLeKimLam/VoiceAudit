# -*- coding: utf-8 -*-
"""Coordinator 12/11: bagging seed thanh vien gop muon (whisper A1 + Zipformer A2), TB logit cac seed -> pred<out>_f*.npy,
roi a2z gop zipwh (tag = out) va chong day du nhu zw.py (q02_wx cho en + q03x0 cot xoa).
  python -m experts.P4.n1111.bag.bag pred --tags "" _s1 [_s2] --out _bag2
  python -m experts.P4.n1111.bag.bag chong --out _bag2
  python -m experts.P4.n1111.bag.bag bao --out _bag2 --md <md>"""
import argparse
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C

D1 = os.path.join(C.P4, "cache", "n1111_m01_nen_vi"); DZ = os.path.join(D1, "a2z")


def pred(tags, out):
    for d in (D1, DZ):
        for f in range(5):
            xs = [np.load(os.path.join(d, f"pred{t}_f{f}.npy")) for t in tags]
            assert all(np.array_equal(xs[0][0], x[0]) for x in xs), (d, f)
            np.save(os.path.join(d, f"pred{out}_f{f}.npy"), np.stack([xs[0][0], np.mean([x[1] for x in xs], 0)]))
        print(f"bag {d}: {tags} -> pred{out}_f*.npy", flush=True)


def chong(out):
    it = C.items_nat()
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        w = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_wx_{s}.pkl"), "rb"))
        z = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_a2z_zipwh{out}_{s}.pkl"), "rb"))
        n = 0
        for i in w:
            if (it.get(i) or {}).get("meta", {}).get("lang") == "vi" and not np.array_equal(np.asarray(w[i]), np.asarray(z[i])):
                w[i] = z[i]; n += 1
        print(f"chong {out} {s}: thay {n} tep vi -> {C.save_oof(f'q02_zwx{out}_{s}', w)}", flush=True)


def bao(out, md):
    from experts.P4.n1111.q02_req10_en import wx
    wx.ARMS = (("STACK", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"),  # STACK = chong day du ZW+X0+W+X (wx.bao can ten STACK lam moc)
                (f"BAG{out}+X0+W+X", "gt_p4_q02_zwxx0" + out + "_{s}_ns005", "A2X"))
    _bd = wx.ba_dong
    wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))
    a = argparse.Namespace(out=md, limit=0, smoke=False, seeds=list(wx.SEEDS), ba=True, dai=False)
    wx.bao(a)
    t = open(md, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", f"# Bagging seed thành viên ({out}) trên chồng đầy đủ", 1)
    open(md, "w", encoding="utf-8").write(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--tags", nargs="+", default=["", "_s1"]); ap.add_argument("--out", required=True); ap.add_argument("--md")
    a = ap.parse_args()
    {"pred": lambda: pred(a.tags, a.out), "chong": lambda: chong(a.out), "bao": lambda: bao(a.out, a.md)}[a.cmd]()
