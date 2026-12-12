# -*- coding: utf-8 -*-
"""GEM_C PP5 (11/12): BAN SAO h6ft8.py + bo assert NaN + CASC=1 (loc som p85, BAO_GEM_C.md). Goc:
vong_1118: BAN SAO cua experts/P4/n1116/ssl_ft/h6ft.py, chi them FT_CD (thu muc oof_ft<FT_TAG>.npy; mac dinh nhu cu).
ssl_ft: BAN SAO cua experts/P4/n1116/ssl_lon/h6w2b.py; them nguon "ft" = w2v-BERT TINH CHINH LoRA (cache/n1116_ssl_ft/oof_ft<FT_TAG>.npy, hang (a) = dau tam_hn).
ssl_lon BAN SAO cua experts/P4/n1113/h6_i8/h6i8.py (khong sua ban goc): them thanh vien w2b = probe w2v-BERT 2.0 dong bang (OOF, bang tam (a)
cua ssl_lon.py = dung thu tu ung.pkl) vao z TB cua cot xoa vi; --en: ap them cho en (z = z(w2b), tren cot 1 cua q06i8d_<s>).
Khong co --vi w2b va khong --en -> tai lap dung h6i8f_<s>. Duoi day la docstring goc.
H6 tren NEN INT8 (CONTEXT #261/#263): cot xoa tep vi = cong thuc H6 (l2.cot1_vi: z TB cua a2z, x1x, x1g; lam 1,0 CO DINH)
ap tren dinh cot 1 cua nen int8 (q06i8d_zw_<s>q), dinh lech bang ung vien fp -> khop +-1 / +-2 khung (nhu q06 day.ap). En giu X0 int8.
Cot ghep = h32f3b_<s> (nhu LAI_G32X8). --g: cong p nen >= g (0 = nhu H6 fp; 0.1 = nhu q06 day).
  python experts/P4/n1113/h6_i8/h6i8.py --g 0.0 --ra h6i8g0   -> oof/<ra>_<s>.pkl (cot 0 = h32f3b, cot 1 = moi)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
sys.path.insert(0, KHO)
os.environ.setdefault("Q03_CD", os.path.join(KHO, "experts", "P4", "cache", "n1113_h6i8")); os.environ.setdefault("Q03X1_CD", os.path.join(os.environ["Q03_CD"], "x1"))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0, x1 as X1  # noqa: E402

LAM, VI = 1.0, ("a2z", "x1x", "x1g")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")


def nguon(tab):
    PR = np.load(os.path.join(X0.CD, "pred.npz")); g = np.full(len(tab["id"]), np.nan)
    for f in range(5):
        x = np.load(os.path.join(X1.CD, f"pred_f{f}.npy")); g[x[:, 0].astype(int)] = x[:, 2]
    T = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_lon", "tam.pkl"), "rb")); n = len(tab["id"])
    assert (T["nhom"][:n] == "a").all() and (T["id"][:n] == tab["id"]).all() and np.allclose(T["tc"][:n], (tab["t"] + 0.5) * C.DT)
    w2b = np.load(os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_lon", f"oof_{os.environ.get('W2B', 'w2vbert')}.npy"))[:n]
    x1b = np.load(os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_lon", "oof_xlsr1b.npy"))[:n]
    ft = np.load(os.path.join(os.environ.get("FT_CD") or os.path.join(KHO, "experts", "P4", "cache", "n1116_ssl_ft"), f"oof_ft{os.environ.get('FT_TAG', '')}.npy"))[:n]
    return {"ft": ft, "a2z": PR["a2z"], "x1x": X1.nap_pred(""), "x1g": g, "w2b": w2b, "x1b": x1b, "wx": (w2b + x1b) / 2}   # wx: TB logit w2v-BERT + XLS-R 1B


CASC = os.environ.get("CASC") == "1"; Q = 85


def loc(t1, tab, G):
    """True = dinh BO (khong chay LoRA): t1 < theta_f; theta_f = phan vi Q cua max-tep t1 tren tep that (nhom G) fold != f."""
    import pandas as pd
    m = np.zeros(len(t1), bool); d = pd.DataFrame({"id": tab["id"], "t": t1})
    for f in range(5):
        r = G & tab["real"] & (tab["fold"] != f) & ~np.isnan(t1)
        th = np.percentile(d[r].groupby("id")["t"].max().values, Q); te = tab["fold"] == f
        m |= te & ~(t1 >= th)
    return m


def cot1(c0, D, i, key, add, ok, g, n):
    nc = c0.copy(); Ds = set(D.tolist())
    for t in D:
        k = key.get((i, int(t))); lech = 0
        for d in (1, -1, 2, -2):
            if k is not None:
                break
            k = key.get((i, int(t) + d)); lech = abs(d)
        if k is None or not ok[k]:
            n["thieu"] += 1; continue
        if c0[t] < g:
            n["cong_bo"] += 1; continue
        n["khop1" if lech == 1 else "khop2" if lech == 2 else "thay"] += 1
        p = 1 / (1 + np.exp(-(X0.lg(np.array([c0[t]]))[0] + add[k]))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--g", type=float, default=0.0); ap.add_argument("--ra", required=True)
    ap.add_argument("--vi", default=",".join(VI)); ap.add_argument("--en", action="store_true"); ap.add_argument("--them", default=""); ap.add_argument("--nen", type=float, default=0); ap.add_argument("--enm", default="w2b"); ap.add_argument("--seeds", default=",".join(SEEDS))
    a = ap.parse_args()
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = nguon(tab)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    L = tab["vi"]; vids = set(tab["id"][L].tolist())
    VIM = a.vi.split(","); E = ~tab["vi"]; eids = set(tab["id"][E].tolist())
    for s in a.seeds.split(","):
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb"))
        dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
        gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32f3b_{s}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & L & ~tab["vss"]
        Zs = {k: X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in VIM}
        if CASC:                                # loc som: z cua ft tinh tren cot DAY DU roi moi bo dinh < theta (nhu hang so co dinh luc chay that)
            t1 = lv + LAM * np.nanmean([Zs[k] for k in VIM if k != "ft"], 0); m = loc(t1, tab, L & ~tab["vss"]); Zs["ft"][m & L] = np.nan
            print(f"  CASC vi {s}: giu {1 - (m & L).sum() / L.sum():.4f} dinh vi", flush=True)
        Z = np.nanmean([Zs[k] for k in VIM], 0) + sum(X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in a.them.split(",") if k)   # --them: cong them (khong vao TB)
        add, ok = LAM * Z, ~np.isnan(Z)
        n = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0); out = {}; ne = dict(n)
        pd_ = np.array([float(dep[i][t, 1]) if (i in dep and t < len(dep[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        ld = X0.lg(pd_); Ze = X0.z_theo_fold(SRC[a.enm], ld, tab["real"] & (pd_ >= X0.SAN) & E, tab["fold"])
        if CASC:
            m = loc(ld, tab, E); Ze[m & E] = np.nan; print(f"  CASC en {s}: giu {1 - (m & E).sum() / E.sum():.4f} dinh en", flush=True)
        adde, oke = LAM * Ze, ~np.isnan(Ze)
        for i, d in dep.items():
            P = np.asarray(d, np.float32)[:, :2].copy()
            if i in gh:
                G = np.asarray(gh[i], np.float32); m = min(len(P), len(G)); P[:m, 0] = G[:m, 0]
            if i in vids and i in v:
                c0 = np.asarray(v[i], np.float32)[:, 1].copy(); c = cot1(c0, X0.dinh(c0), i, key, add, ok, a.g, n)
                m = min(len(P), len(c)); P[:m, 1] = c[:m]
            elif a.en and i in eids:
                c0 = P[:, 1].copy(); P[:, 1] = cot1(c0, X0.dinh(c0), i, key, adde, oke, a.g, ne)
            if a.nen:                           # nen don dieu p > 0,5: sigmoid(logit / k) — tranh bao hoa 1,0 o fp16 (hoa nguong), khong doi thu hang
                c = P[:, 1].astype(np.float64); h = c > 0.5; c[h] = 1 / (1 + np.exp(-X0.lg(c[h]) / a.nen)); P[:, 1] = c
            out[i] = P
        print(f"{a.ra}_{s}: g {a.g}, vi {VIM} + {a.them or '-'} {n}, en {ne if a.en else 'giu'} ->", C.save_oof(f"{a.ra}_{s}", out), flush=True)


if __name__ == "__main__":
    main()
