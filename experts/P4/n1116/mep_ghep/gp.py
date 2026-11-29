# -*- coding: utf-8 -*-
"""mep_ghep buoc 1: GIAI PHAU Req 11 ghep (11g = TB IoU max cua thao tac ghep co dong ghep giao, contrib1011) tren bound da ghep_thu,
THUOC CUOI (higher + tach xoa), giai ma A2X @ 0,5 % (y het tc.py / wx.do_bound). Moi thao tac ghep (tep khong Constraint 04):
  dong giao IoU max, sai so mep es / et, nguyen nhan IoU < 0,8 (sua rieng mep trai / phai / ca hai), dinh cot 0 quanh mep that.
  python experts/P4/n1116/mep_ghep/gp.py --bound gt_p4_tr3_vft4v_ns005 [--limit N]   -> cache/n1116_mep_ghep/gp_<bound>.pkl"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
from scipy.signal import find_peaks

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1116_mep_ghep")
DT = 0.02


def iou(a, b) -> float:
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0])); u = max(a[1], b[1]) - min(a[0], b[0])
    return i / u if u > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4 import giai_ma_hoc as GH
    from experts.P4.do_dinh_vi import _edits03, _same
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    if a.limit:
        sets = {lg: v[::max(1, len(v) // a.limit)][:a.limit] for lg, v in sets.items()}
        ctx.ids = sets["vi"] + sets["en"]
    u = wx.giai_ma("A2X", KCD.Q2)
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u()
    t5, t4 = GH._thr(ctx, 0.005), GH._thr(ctx, 0.005 - KCD.Q2)
    out = []
    for lg, ids in sets.items():
        for i in ids:
            r = R[i]
            if RC.constraint_reasons(r) is not None:
                continue
            P = ctx.PB[i]; c0 = P[:, 0].astype(float); dur = len(P) * DT
            tau = ctx.t(t4[0], i) if dur <= KCD.DMAX else ctx.t(t5[0], i)      # nguong dinh ghep thuc dung cua giai ma
            pk, pr = find_peaks(c0, height=tau, distance=15); tp = (pk + 0.5) * DT
            G = _same(RC.live_rows(r), "ghep")
            for e, ty in _edits03(r):
                if ty != "ghep":
                    continue
                s, t = float(e["start"]), float(e["end"])
                ov = [iou((x["start"], x["end"]), (s, t)) for x in G]
                o = dict(id=i, lg=lg, kind=ctx.items[i]["kind"], fold=ctx.fold[i], s=s, t=t, dur=t - s, dfile=dur, tau=tau, npk=len(pk),
                         pk=tp.tolist(), ph=(pr["peak_heights"] / tau).tolist(), nrow=len(G), iou=0.0, hit=False)
                # max cot 0 / tau va vi tri dinh cao nhat trong +-0,5 s quanh moi mep that
                for nm, m in (("s", s), ("t", t)):
                    lo, hi = max(0, int((m - .5) / DT)), min(len(c0), int((m + .5) / DT) + 1)
                    j = lo + int(np.argmax(c0[lo:hi])); o["z" + nm] = c0[j] / tau; o["d" + nm] = (j + .5) * DT - m
                    near = np.abs(tp - m); o["pkd" + nm] = float(near.min()) if len(tp) else np.inf   # dinh >= tau gan mep that nhat
                if ov and max(ov) > 0:
                    x = G[int(np.argmax(ov))]
                    o.update(hit=True, iou=max(ov), rs=x["start"], rt=x["end"], es=x["start"] - s, et=x["end"] - t, via=str(x.get("via")),
                             cap=bool(x.get("cap")), rlen=x["end"] - x["start"],
                             iou_L=iou((s, x["end"]), (s, t)), iou_R=iou((x["start"], t), (s, t)))
                    for nm in ("rs", "rt"):                               # mep dong co nam tren dinh >= tau khong
                        o["pk_" + nm] = float(np.abs(tp - o[nm]).min()) if len(tp) else np.inf
                out.append(o)
    os.makedirs(CD, exist_ok=True)
    pickle.dump(out, open(os.path.join(CD, f"gp_{a.bound}{'_lim' if a.limit else ''}.pkl"), "wb"))
    for lg in ("vi", "en"):
        H = [o for o in out if o["lg"] == lg and o["hit"]]
        print(f"{lg}: {sum(o['lg'] == lg for o in out)} thao tac ghep, {len(H)} co dong giao, 11g = {np.mean([o['iou'] for o in H]):.4f}")


if __name__ == "__main__":
    main()
