# -*- coding: utf-8 -*-
"""ssl_ghep buoc 1: GIAI PHAU Req 10 ghep (10g) tren mot bound da ghep_thu, THUOC CUOI (higher + tach xoa), giai ma A2X @ 0,5 % (nhu tc.py / wx.do_bound).
Moi thao tac ghep that (tep khong Constraint 04): nhom ton that = k07_req10.loai (ok / lech_* / nham_loai / mat_dong / z*) + chi tiet:
  max cot 0 trong +-0,5 s quanh MOI mep that (/ nguong ghep tg), sai so mep cua dong giao tot nhat.
  python experts/P4/n1116/ssl_ghep/giai_phau.py --bound gt_p4_tr3_vft4v_ns005 [--limit N]"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import Counter

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_ghep")


def _win(a, t, w=0.5, dt=0.02):
    return float(a[max(0, int((t - w) / dt)):int((t + w) / dt) + 1].max(initial=0.0))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4 import giai_ma_hoc as GH
    from experts.P4.do_dinh_vi import _edits03, _same
    from experts.P4.n1011.k07_req10.req10 import loai
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True                              # thuoc cuoi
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
            r = R[i]; P = ctx.PB[i]; tg, tx, tl = ctx.t(t5[0], i), ctx.t(t5[1], i), ctx.t(t4[0], i)
            G = _same(RC.live_rows(r), "ghep")
            for (e, ty), (_, c) in zip(_edits03(r), loai(r, P, tg, tx)):
                if ty != "ghep":
                    continue
                s, t = float(e["start"]), float(e["end"])
                hit = [x for x in G if RC.seg_match(e, x, ty)]
                es = et = np.nan; via = ""
                if hit:
                    x = min(hit, key=lambda x: max(abs(x["start"] - s), abs(x["end"] - t)))
                    es, et, via = x["start"] - s, x["end"] - t, str(x.get("via")) + ("_cap" if x.get("cap") else "")
                out.append(dict(id=i, lg=lg, fold=ctx.fold[i], kind=ctx.items[i]["kind"], cat=c, s=s, t=t, dur=t - s, zs=_win(P[:, 0], s) / tg, zt=_win(P[:, 0], t) / tg,
                                tl=tl / tg, es=es, et=et, via=via, nrow=len(G), dfile=len(P) * 0.02))
    os.makedirs(CD, exist_ok=True)
    pickle.dump(out, open(os.path.join(CD, f"giai_phau_{a.bound}.pkl"), "wb"))
    for lg in ("vi", "en"):
        E = [o for o in out if o["lg"] == lg and o["cat"] != "c04"]; n = len(E)
        print(f"\n## {lg}: {n} thao tac ghep (khong c04), 10g = {sum(o['cat'] == 'ok' for o in E) / n:.4f}")
        for k, v in Counter(o["cat"] for o in E).most_common():
            print(f"  {k:14s} {v:5d} {v / n:.3f}")
        L = [o for o in E if o["cat"].startswith("lech")]
        if L:
            es, et = np.abs([o["es"] for o in L]), np.abs([o["et"] for o in L])
            mot = ((es <= .5) ^ (et <= .5)).mean(); hai = ((es > .5) & (et > .5)).mean()
            print(f"  lech ({len(L)}): 1 mep sai {mot:.3f}, 2 mep sai {hai:.3f}; |sai| mep sai: trung vi {np.median(np.r_[es[es > .5], et[et > .5]]):.2f}s, "
                  f"<= 1 s {np.mean(np.r_[es[es > .5], et[et > .5]] <= 1):.3f}; mep sai CO dinh >= tg trong +-0,5 s quanh mep that: "
                  f"{np.mean([(o['zs'] if abs(o['es']) > .5 else o['zt']) >= 1 for o in L]):.3f}; via {Counter(o['via'] for o in L).most_common()}")
        K = [o for o in E if o["cat"] not in ("ok", "c04") and not o["cat"].startswith("lech")]
        if K:
            mz = np.array([max(o["zs"], o["zt"]) for o in K]); mn = np.array([min(o["zs"], o["zt"]) for o in K])
            print(f"  khong dong ({len(K)}): max(z mep) >= 1 {np.mean(mz >= 1):.3f}, >= tl/tg {np.mean(mz >= np.array([o['tl'] for o in K])):.3f}; "
                  f"CA HAI mep >= 1 {np.mean(mn >= 1):.3f}; trung vi max z {np.median(mz):.2f}; tep co dong ghep khac {np.mean([o['nrow'] > 0 for o in K]):.3f}")
        print("  theo kind: " + "; ".join(f"{k} {np.mean([o['cat'] == 'ok' for o in E if o['kind'] == k]):.2f} ({sum(o['kind'] == k for o in E)})"
                                          for k in sorted({o['kind'] for o in E})))
        d = np.array([o["dur"] for o in E]); ok = np.array([o["cat"] == "ok" for o in E])
        print("  theo do dai doan: " + "; ".join(f"{lo}-{hi}s {ok[(d >= lo) & (d < hi)].mean():.2f} ({((d >= lo) & (d < hi)).sum()})"
                                                for lo, hi in ((0, .3), (.3, .6), (.6, 1), (1, 2), (2, 99))))


if __name__ == "__main__":
    main()
