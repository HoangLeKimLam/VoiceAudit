# -*- coding: utf-8 -*-
"""q13: do don bay khoa truoc (CONG_DAT_TRUOC.txt) + mo phong tin hieu doc lap, mot seed / lan.
  python -m experts.P4.n1111.q13_req10_vi.don --seed vft4v --out <pkl>"""
import argparse
import pickle
import sys
import time

import numpy as np

from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a1 as A1
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from experts.P4.n1111.q02_req10_en import wx
from experts.P4.n1111.q13_req10_vi.q13 import BOUND, Q

DT = C.DT
DS = (0.5, 1.0, 1.5, 2.0, 2.5)


def chay(ctx, ids, q2=KCD.Q2, xvi=False):
    for k in ("_r3", "_th"):
        getattr(ctx, k).clear()
    ctx.__dict__.pop("_cap", None)
    orig = wx.cap_x
    if xvi:
        wx.cap_x = lambda P, lang: orig(P, "en")          # L1: cap tren max(c0, c1) cho moi ngon ngu
    u = wx.giai_ma("A2X", q2)
    keep = ctx.ids
    try:
        ctx.ids = ids["vi"] + ids["en"]
        R = {r["id"]: r for r in ctx.records(Q, 0.005, 0.0025, 0.0)}
    finally:
        ctx.ids = keep; u(); wx.cap_x = orig
    out = {}
    for lg in ("vi", "en"):
        x = KCD._chi([R[i] for i in ids[lg]]); x.pop("per")
        out[lg] = x
    return out


def main():
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", required=True); ap.add_argument("--out", required=True); ap.add_argument("--chi", default="LS")
    a = ap.parse_args(); t0 = time.time()
    ctx = F9.Ctx9(BOUND.format(s=a.seed), BOUND.format(s=a.seed), "h2", F.NAT_SETS, drop_real_src=("vss",))
    ids = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and str(ctx.items[i]["meta"].get("source")) != "vss"],
           "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    res = {}
    pr = lambda nm, x: print(f"{a.seed} {nm}: vi R10g {x['vi']['10g']:.4f} 7a {x['vi']['7a']:.4f} 7b {x['vi']['7b']:.4f} vg {x['vi']['vg']} v03 {x['vi']['v03']} | en R10g {x['en']['10g']:.4f} 7a {x['en']['7a']:.4f} vg {x['en']['vg']} ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    arms = [("nen", {})]
    if "L" in a.chi:
        arms += [("L1_xvi", {"xvi": True}), ("L2_q2_02", {"q2": 0.002}), ("L1L2_bao_kem", {"xvi": True, "q2": 0.002})]
    for nm, kw in arms:
        res[nm] = chay(ctx, ids, **kw); pr(nm, res[nm])
    if "S" in a.chi:
        vi = set(ids["vi"]) | {i for i in ctx.real if ctx.lang[i] == "vi"}
        goc = {i: ctx.PB[i][:, 0].copy() for i in vi}
        rng = np.random.default_rng(12)
        pk, eps, y = {}, {}, {}
        for i in sorted(vi):
            J = [float(v) for e in ctx.items[i]["meta"].get("edits", []) if RC.is_segment(e) and RC.edit_type(e) == "ghep" for v in (e["start"], e["end"])]
            D = A1.dinh(goc[i]); pk[i] = D
            y[i] = np.array([any(abs((t + .5) * DT - j) <= C.TOL for j in J) for t in D], float)
            eps[i] = rng.standard_normal(len(D))
        for d in DS:
            for i in vi:
                c0 = goc[i]; nc = c0.copy(); D = pk[i]; Ds = set(D.tolist())
                if len(D):
                    lg = A1._lg(c0[D]) + d * (d * y[i] + eps[i]) - d * d / 2
                    p = 1 / (1 + np.exp(-lg)); nc[D] = p
                    for k, t in enumerate(D):
                        for dd in (-1, 1):
                            if 0 <= t + dd < len(nc) and (t + dd) not in Ds:
                                nc[t + dd] = min(c0[t + dd] * p[k] / c0[t], p[k])
                ctx.PB[i][:, 0] = nc
            for i in ctx.real:
                if i in vi:
                    ctx.mb[i] = ctx.PB[i][:, :2].max(0)
            nm = f"S_d{d}"; res[nm] = chay(ctx, ids); pr(nm, res[nm])
        n1 = sum(y[i].sum() for i in vi); n = sum(len(y[i]) for i in vi)
        print(f"{a.seed} mo phong: {int(n)} dinh vi, duong {int(n1)}", flush=True)
    pickle.dump(res, open(a.out, "wb")); print("->", a.out)


if __name__ == "__main__":
    main()
