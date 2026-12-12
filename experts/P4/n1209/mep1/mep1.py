# -*- coding: utf-8 -*-
"""09/12 MEP1 (CONTEXT #538): ghep cap mep cho dong ghep mot dinh (rong <= 0,5 s) voi dinh cot 0 duoi nguong cao nhat trong PAIR_S.
theta(lg, fold) = phan vi Q chieu cao dinh cot 0 tren tep THAT fold khac (khong nhan). CHAY TRONG CAY VA_i8du.
  mep1.py --bound gt_p4_w6b2m3mulcqg_{s}_ns005 --tag mulcqg -> cache/n1209_mep1/mep1_<tag>.json + .md"""
import argparse, collections, copy, json, os, sys
import numpy as np
from scipy.signal import find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1209_mep1")
S3, WMAX = ("vft4v", "vft4vs1", "vft4vs2"), 0.5
KEYS = ("7a", "7b", "10g", "10x", "11g", "4", "p0_10P4", "p0_11P4")


def peaks(c):
    pk, pr = find_peaks(c.astype(float), height=0.0, distance=D.MAXD)
    return (pk + 0.5) * D.DT, pr["peak_heights"]


def m1(r, P, th):
    rows = [dict(x) for x in r.get("rows") or []]
    g = [x for x in rows if x.get("via") == "ranh_gioi_ghep" and x.get("start") is not None]
    t, h = peaks(P[:, 0]); n = 0
    for x in g:
        s, e = float(x["start"]), float(x["end"])
        if e - s > WMAX:
            continue
        a, b = int(s / D.DT), max(int(np.ceil(e / D.DT)), int(s / D.DT) + 1)
        ta = (a + int(np.argmax(P[a:b, 0])) + 0.5) * D.DT
        ok = (h >= th) & (np.abs(t - ta) >= 0.5) & (np.abs(t - ta) <= D.PAIR_S)
        for k in np.flatnonzero(ok):
            ok[k] = not any(y is not x and float(y["start"]) <= t[k] <= float(y["end"]) for y in g)
        if ok.any():
            k = np.flatnonzero(ok)[np.argmax(h[ok])]; x["start"], x["end"] = min(ta, t[k]), max(ta, t[k]); n += 1
    return {**r, "rows": rows}, n


def m2(r, P, R, th):
    """MEP2 (#540): keo dong ghep mot dinh theo cot VUNG doan ghep r (PR[:, 4])."""
    rows = [dict(x) for x in r.get("rows") or []]; n = 0; T = len(R); w, hmax = int(0.3 / D.DT), int(0.1 / D.DT)
    for x in rows:
        if x.get("via") != "ranh_gioi_ghep" or x.get("start") is None or float(x["end"]) - float(x["start"]) > WMAX:
            continue
        a, b = int(float(x["start"]) / D.DT), max(int(np.ceil(float(x["end"]) / D.DT)), int(float(x["start"]) / D.DT) + 1)
        k0 = min(a + int(np.argmax(P[a:b, 0])), T - 1)
        sp, sm = R[k0 + 1:k0 + 1 + w], R[max(k0 - w, 0):k0]
        d, m = (1, sp.mean()) if sp.size and (not sm.size or sp.mean() >= sm.mean()) else (-1, sm.mean() if sm.size else 0.0)
        if m < th:
            continue
        k, last, gap = k0, k0, 0
        while 0 <= k + d < T and abs(k + d - k0) * D.DT <= D.PAIR_S and gap <= hmax:
            k += d
            if R[k] >= th:
                last, gap = k, 0
            else:
                gap += 1
        if abs(last - k0) * D.DT >= 0.5:
            ta, te = (k0 + 0.5) * D.DT, (last + 0.5) * D.DT; x["start"], x["end"] = min(ta, te), max(ta, te); n += 1
    return {**r, "rows": rows}, n


def chi(rs):
    m = {k: float(v) for k, v in KCD._chi(rs).items() if isinstance(v, (int, float, np.number))}
    m.update({f"p0_{k}": v for k, v in s5b.chi(rs).items()}); return m


def main():
    global D, KCD, s5b
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--luat", default="m1", choices=["m1", "m2"]); a = ap.parse_args()
    import s5b
    from v6.boundary import fuse9 as F9, fusion as F, detect as D
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    global QS; QS = (0.99, 0.95, 0.999) if a.luat == "m1" else (0.99, 0.95, 0.995)
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); os.makedirs(CD, exist_ok=True); out = {}
    for s in S3:
        b = a.bound.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",)); assert a.luat == "m1" or ctx.nreg >= 3, ctx.nreg
        goc = KCD.ZA1_PKL; KCD.ZA1_PKL = os.path.join(KHO, "experts", "P4", "cache", f"giai_ma_hoc_{b.replace('gt_p4_', '')}.pkl"); assert os.path.exists(KCD.ZA1_PKL)
        u = wx.giai_ma("A2X", KCD.Q2)
        try:
            rec = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
        finally:
            u(); KCD.ZA1_PKL = goc
        H = collections.defaultdict(list)
        for i in ctx.real:
            H[(ctx.lang[i], ctx.fold[i])].append(peaks(ctx.PB[i][:, 0])[1] if a.luat == "m1" else ctx.PR[i][:, 4])
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
        R = {}
        for lg, ids in sets.items():
            R[f"GOC|{lg}"] = chi([rec[i] for i in ids])
            for q in QS:
                th = {k: float(np.quantile(np.concatenate([v for (l, f), vs in H.items() if l == lg and f != k for v in vs]), q)) for k in range(5)}
                rs, nn = [], 0
                for i in ids:
                    r2, n = m1(rec[i], ctx.PB[i], th[ctx.fold[i]]) if a.luat == "m1" else m2(rec[i], ctx.PB[i], ctx.PR[i][:, 4], th[ctx.fold[i]]); rs.append(r2); nn += n
                    assert len(r2["rows"]) == len(rec[i]["rows"]) and r2["final"] == rec[i]["final"]
                R[f"Q{q}|{lg}"] = chi(rs) | {"n_doi": nn, "theta": th}
            print(s, lg, {k: round(R[k]["p0_10P4"], 4) for k in R if k.endswith(lg)}, flush=True)
        out[s] = R; del ctx
    p = os.path.join(CD, f"mep1_{a.tag}{'_m2' if a.luat == 'm2' else ''}.json"); json.dump(out, open(p, "w"), indent=1)
    L = [f"# MEP{a.luat[1]} ({a.tag}) — A2X + A1R, TB 3 nền (cổng #538: Q 0,99)", "", "| lg | bản | " + " | ".join(KEYS) + " | dòng đổi / nền |", "|---|---|" + "---|" * (len(KEYS) + 1)]
    for lg in ("en", "vi"):
        for v in ("GOC",) + tuple(f"Q{q}" for q in QS):
            L.append(f"| {lg} | {v} | " + " | ".join(f"{np.mean([out[s][f'{v}|{lg}'][k] for s in S3]):.4f}" for k in KEYS)
                     + f" | {np.mean([out[s][f'{v}|{lg}'].get('n_doi', 0) for s in S3]):.1f} |")
    L += ["", "Theo nền, Req 10 P4 en: " + "; ".join(f"{s} GOC {out[s]['GOC|en']['p0_10P4']:.4f} → Q0,99 {out[s]['Q0.99|en']['p0_10P4']:.4f}" for s in S3)]
    open(p.replace(".json", ".md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
