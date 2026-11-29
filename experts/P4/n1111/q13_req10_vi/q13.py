# -*- coding: utf-8 -*-
"""q13_req10_vi (12/11): chan doan Req 10 ghep vi (b) tren ban ung vien ZW(bag2)+X0+W+X @ 0,5 %.
Khung = dung wx.do_bound: Ctx9(gt_p4_q02_zwxx0_bag2_<s>_ns005, bo that VSS) + giai ma A1 + A2X; vi = natvi khong VSS.
  python -m experts.P4.n1111.q13_req10_vi.q13 do --seed vft4v --out <pkl>     (bang tung thao tac ghep vi + kiem tai lap 10g)
Moi thao tac ghep: nhom ton that (nhu k07 R10.loai, chia nho), dong ghep giao tot nhat, dinh cot 0 gan hai mep, nguong don / cap / xoa,
diem cap B cua cap dinh 'oracle' (dinh gan mep trai x dinh gan mep phai). Khong doi gi trong he thong."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from experts.P4.n1111.q02_req10_en import wx

DT, TOL, Q, Q2, DMAX = C.DT, 0.5, 0.005, KCD.Q2, KCD.DMAX
BOUND = "gt_p4_q02_zwxx0_bag2_{s}_ns005"


def nap_ctx(s: str, lang: str = "vi"):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9(BOUND.format(s=s), BOUND.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",))
    st = "v6natvi" if lang == "vi" else "v6naten"
    ids = [i for i in ctx.ids if ctx.items[i]["set"] == st and (lang == "en" or str(ctx.items[i]["meta"].get("source")) != "vss")]
    return ctx, ids


def ban_ghi(ctx, ids, gm: str = "A2X", q: float = Q, q2: float = Q2) -> dict:
    ctx._r3.clear(); ctx.__dict__.pop("_cap", None)
    u = wx.giai_ma(gm, q2)
    keep = ctx.ids
    try:
        ctx.ids = ids
        R = {r["id"]: r for r in ctx.records(q, 0.005, 0.0025, 0.0)}
    finally:
        ctx.ids = keep; u()
    return R


def dinh(a: np.ndarray):
    pk, pr = find_peaks(a.astype(float), height=0.02, distance=15)
    return pk, pr["peak_heights"]


def gan(pk, h, t: float):
    """dinh gan moc t nhat: (khoang cach s, chieu cao, khung) hoac (inf, 0, -1)."""
    if not len(pk):
        return np.inf, 0.0, -1
    d = np.abs((pk + 0.5) * DT - t); k = int(np.argmin(d))
    return float(d[k]), float(h[k]), int(pk[k])


def win(a, t, w=TOL):
    lo, hi = max(0, int((t - w) / DT)), min(len(a), int(np.ceil((t + w) / DT)) + 1)
    return float(a[lo:hi].max()) if hi > lo else 0.0


def bang(ctx, ids, R: dict) -> list:
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import _edits03, _same
    th = {q_: ctx.th("b0", {i: ctx.mb[i][0] for i in ctx.real}, q_) for q_ in (Q, Q - Q2)}
    tx = ctx.th("b1", {i: ctx.mb[i][1] for i in ctx.real}, Q)
    tcap = ctx.th("capBx", {i: ctx._cap["Bx"][i][0] for i in ctx.real}, Q2) if "_cap" in ctx.__dict__ else None
    out = []
    for i in ids:
        r = R[i]
        if RC.constraint_reasons(r) is not None:
            continue
        P = ctx.PB[i]; dur = len(P) * DT
        tg = ctx.t(th[Q - Q2] if dur <= DMAX else th[Q], i); tgo = ctx.t(th[Q], i); txi = ctx.t(tx, i)
        rows = RC.live_rows(r); G, X = _same(rows, "ghep"), _same(rows, "xoa")
        ed = _edits03(r)
        pk0, h0 = dinh(P[:, 0]); pkm, hm = dinh(np.maximum(P[:, 0], P[:, 1]))
        cap = ctx._cap["Bx"][i] if "_cap" in ctx.__dict__ and i in ctx._cap["Bx"] else (0.0, None)
        ng = sum(ty == "ghep" for _, ty in ed)
        for e, ty in ed:
            if ty != "ghep":
                continue
            s, t = float(e["start"]), float(e["end"])
            ok = any(RC.edge_ok(e, x, ty) for x in G)
            hit = [x for x in G if RC.seg_match(e, x, ty)]
            bx = max(hit, key=lambda x: RC.iou((x["start"], x["end"]), (s, t))) if hit else None
            other = [o for o, to in ed if to == "ghep" and o is not e]
            ds = [min(abs(float(o["start"]) - t), abs(s - float(o["end"]))) for o in other]
            dS, hS, kS = gan(pk0, h0, s); dT, hT, kT = gan(pk0, h0, t)
            dSm, hSm, _ = gan(pkm, hm, s); dTm, hTm, _ = gan(pkm, hm, t)
            capor = 0.0
            if kS >= 0 and kT >= 0 and kT > kS:
                capor = float(np.sqrt(min(P[kS, 0], P[kT, 0]) * float(np.mean(P[kS:kT + 1, 4], dtype=np.float64))))
            xo = [x for x in X if RC.iou((x["start"], x["end"]), (s, t)) > 0 or min(RC.joint_dist(s, x), RC.joint_dist(t, x)) <= TOL]
            out.append(dict(
                id=i, fold=ctx.fold[i], dur=dur, s=s, t=t, L=t - s, kind=str(ctx.items[i]["kind"]), fade=e.get("fade_ms"), nw=e.get("n_words"),
                sub=e.get("sub"), ng=ng, nx=sum(ty_ == "xoa" for _, ty_ in ed), dgan=min(ds) if ds else np.inf,
                ok=ok, hit=bool(hit), nham=bool(xo) and not hit,
                bx=None if bx is None else (bx["start"], bx["end"], bool(bx.get("cap")), float(bx.get("margin", np.nan))),
                hai_cho=bool(bx is not None and any(RC.iou((bx["start"], bx["end"]), (float(o["start"]), float(o["end"]))) > 0 for o in other)),
                nG=len(G), nX=len(X), tg=tg, tgo=tgo, tx=txi, tcap=ctx.t(tcap, i) if tcap else np.nan,
                wS=win(P[:, 0], s), wT=win(P[:, 0], t), wSm=win(np.maximum(P[:, 0], P[:, 1]), s), wTm=win(np.maximum(P[:, 0], P[:, 1]), t),
                dS=dS, hS=hS, dT=dT, hT=hT, dSm=dSm, hSm=hSm, dTm=dTm, hTm=hTm, capor=capor,
                cap=(float(cap[0]), None if cap[1] is None else (cap[1][0] * DT, (cap[1][1] + 1) * DT)),
                mid4=float(np.mean(P[int(s / DT):max(int(s / DT) + 1, int(t / DT)), 4])),
                rows=[(x["start"], x["end"], "g" if RC.row_type(x) == "ghep" else "x", bool(x.get("cap"))) for x in rows if RC.is_segment(x)]))
    return out


def do(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    ctx, ids = nap_ctx(a.seed)
    print(f"{a.seed}: nap ctx {len(ids)} tep vi (b) ({time.time() - t0:.0f}s)", flush=True)
    R = ban_ghi(ctx, ids)
    x = KCD._chi([R[i] for i in ids])
    print(f"{a.seed}: R10g {x['10g']:.4f} 7a {x['7a']:.4f} 7b {x['7b']:.4f} 11g {x['11g']:.4f} vu oan ghep/03 {x['vg']}/{x['v03']} tren {x['nt']} ({time.time() - t0:.0f}s)", flush=True)
    B = bang(ctx, ids, R)
    real = [dict(id=i, fold=ctx.fold[i], m0=float(ctx.mb[i][0]), m1=float(ctx.mb[i][1]), dur=len(ctx.PB[i]) * DT) for i in ctx.real if ctx.lang[i] == "vi"]
    pickle.dump(dict(chi={k: v for k, v in x.items() if k != "per"}, per=x["per"], bang=B, real=real), open(a.out, "wb"))
    n = len(B); k = sum(b["ok"] for b in B)
    print(f"{a.seed}: {n} thao tac ghep, ok {k} = {k / n:.4f} -> {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seed", default="vft4v"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"do": do}[a.cmd](a)
