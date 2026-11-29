# -*- coding: utf-8 -*-
"""mep_ghep buoc 2a: TRAN (oracle, dung nhan — CHI chan doan, khong nop): neu cot 0 co mot DINH PHU duoi nguong (alpha x dinh neo, < tau,
khong doi max tep) dung o mep KIA cua thao tac ghep ma giai ma dang chi co mot dinh, thi giai ma co dinh (decode_file + A1 + A2X, thuoc cuoi)
co dung no khong, 11g tang bao nhieu. Mot lan nap Ctx9, nhieu bien the trong process (cot 0 doi -> xoa cache nguong / dong).
  python experts/P4/n1116/mep_ghep/orc.py --bound gt_p4_tr3_vft4v_ns005"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
DT = 0.02


def nap(bound: str):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    return ctx, sets


def do(ctx, sets) -> dict:
    """metric A2X @ 0,5 % (y het wx.do_bound) tren PB hien tai; xoa moi cache phu thuoc PB."""
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    ctx._th, ctx._r3 = {}, {}
    ctx.__dict__.pop("_cap", None)
    ctx.mb = {i: ctx.PB[i][:, :2].max(0) for i in ctx.real}
    u = wx.giai_ma("A2X", KCD.Q2)
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u()
    return {lg: {k: v for k, v in KCD._chi([R[i] for i in ids]).items() if k != "per"} for lg, ids in sets.items()}


def oracle(ctx, alpha: float, maxdur: float, dmax: int = 10**6) -> dict:
    """{id: c0 moi} cho tep nat KHONG that: moi thao tac ghep dur < maxdur co dinh >= tau o MOT mep (<= 0,1 s) va mep kia khong co ->
    dat dinh phu alpha x dinh neo tai khung mep kia (2 khung ke 0,7x, lay max)."""
    from scipy.signal import find_peaks
    from experts.P4 import giai_ma_hoc as GH
    from experts.P4.do_dinh_vi import _edits03
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    t5, t4 = GH._thr(ctx, 0.005), GH._thr(ctx, 0.005 - KCD.Q2)
    out, n = {}, 0
    for i in ctx.ids:
        if ctx.items[i]["real"]:
            continue
        E = [e for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        if not E:
            continue
        c = ctx.PB[i][:, 0].copy(); T = len(c)
        tau = ctx.t(t4[0], i) if T * DT <= KCD.DMAX else ctx.t(t5[0], i)
        pk, _ = find_peaks(c.astype(float), height=tau, distance=15); tp = (pk + .5) * DT
        if not len(pk):
            continue
        for e in E:
            s, t = float(e["start"]), float(e["end"])
            if t - s >= maxdur:
                continue
            ds, dt_ = np.abs(tp - s).min(), np.abs(tp - t).min()
            if min(ds, dt_) > .1 or max(ds, dt_) <= .1:
                continue
            a = pk[np.argmin(np.abs(tp - (s if ds < dt_ else t)))]; o = t if ds < dt_ else s
            k = min(T - 1, max(0, int(round(o / DT - .5))))
            if abs(k - a) > dmax:
                continue
            v = alpha * c[a] if alpha > 0 else -alpha * min(c[a], tau)     # alpha < 0 (viet "s0.95"): |alpha| x min(neo, tau) (sat nguong)
            for d, f in ((0, 1.0), (-1, .7), (1, .7)):
                if 0 <= k + d < T and abs(k + d - a) > 1:
                    c[k + d] = max(c[k + d], f * v)
            n += 1
        out[i] = c
    print(f"  oracle alpha {alpha} maxdur {maxdur}: {n} dinh phu tren {len(out)} tep", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True)
    ap.add_argument("--bt", nargs="+", default=["0.5:0.3", "0.3:0.3", "0.5:9.9"], help="alpha:maxdur[:dmax khung]")
    a = ap.parse_args()
    ctx, sets = nap(a.bound)
    goc = {i: ctx.PB[i][:, 0].copy() for i in ctx.ids}
    res = {"TR3": do(ctx, sets)}
    for bt in a.bt:
        x = [float(v.replace("s", "-")) for v in bt.split(":")]; alpha, md = x[0], x[1]; dm = int(x[2]) if len(x) > 2 else 10**6
        new = oracle(ctx, alpha, md, dm)
        for i, c in new.items():
            ctx.PB[i][:, 0] = c.astype(np.float16).astype(np.float32)
        res[f"OR {bt}"] = do(ctx, sets)
        for i in new:
            ctx.PB[i][:, 0] = goc[i]
    for k, r in res.items():
        print(k, " | ".join(f"{lg}: 7a {r[lg]['7a']:.4f} 10g {r[lg]['10g']:.4f} 11g {r[lg]['11g']:.4f} vg {r[lg]['vg']}" for lg in ("vi", "en")), flush=True)


if __name__ == "__main__":
    main()
