# -*- coding: utf-8 -*-
"""q14 (CONTEXT #220): 6 cau hinh CO DINH cong RTF cho ban bagging. Khong sua ma co san: dung lai a2z / wx / x0 / q06 he_so / q12 bao.
  C1 bag2+G1 · C2 bag3+G1 · C3 C2 + cong W en (p nen >= 0,1) · C4 C3 + cong X0 cot 1 >= 0,1 (thay 0,02)
  C5 bag3 chi A1 (Zip s0) + G1 + W + X0 cong · C6 bag3 chi Zip (A1 s0) + G1 + W + X0 cong
  gop  --seeds ...  -> q14_rtf_cong/oof/{c1..c6}_<s>.pkl (cot ghep), x0g10_<s>.pkl (cot xoa cong 0,1); KIEM: cong tat phai trung
                       q02_zwx_bag3_<s> (cot 0), q02_wx_<s> (en cot 0), q03x0_<s> (cot 1) -> in KIEM_DAT
  rtf               -> out/rtf.json (phuong phap q12: so ung vien OOF theo tep duoi dung cong x chi phi lo 4 luong that + nen S-b)
  bao  --seeds ...  -> do_bound @ 0,5 % (A2X) moi bound, cache out/bd_<bound>.json; --md -> bang + cong #220
  selftest"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
from experts.P4.n1111.q02_req10_en import wx
from experts.P4.n1111.q03_xoa_tvien import x0 as X0
from experts.P4.n1111.q06_rtf import thanh_vien as TV

HERE = os.path.dirname(os.path.abspath(__file__))
OO, OUT = os.path.join(HERE, "oof"), os.path.join(HERE, "out")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
G = 0.1
# ten: (tag Zipformer, tag A1, cong W en, nguong X0 cot 1)
CFG = {"c1": ("_bag2", "_bag2", False, 0.02), "c2": ("_bag3", "_bag3", False, 0.02), "c3": ("_bag3", "_bag3", True, 0.02),
       "c4": ("_bag3", "_bag3", True, 0.1), "c5": ("", "_bag3", True, 0.1), "c6": ("_bag3", "", True, 0.1)}
NK = {"": 1, "_bag2": 2, "_bag3": 3}
REF = ("REF", "gt_p4_q02_zwxx0_{s}_ns005")                      # ban 1 seed ZW+X0+W+X (bound co san, khong G1)
BOUND = "gt_p4_q14_{c}_{s}_ns005"


def ld(p):
    return pickle.load(open(p, "rb"))


def is_nat(it, lang):
    return it is not None and it["meta"].get("lang") == lang and it["set"] in C.NAT and it["cfg"] == "goc"


def save(name, out):
    os.makedirs(OO, exist_ok=True); p = os.path.join(OO, f"{name}.pkl")
    pickle.dump({i: np.asarray(v, np.float16) for i, v in out.items()}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return p


def cot_ghep(s, zf, a1t, wcong, g, ctx):
    """cot 0: vi = a2z.gop zipwh (tag zf, tag1 a1t) tren nen tho <s>, cong G1 (p nen < g giu nen); en = W (A1 s0) tren m01_nen_vi_<s>, cong neu wcong.
    Hang so z giu nguyen nhu ban khong cong (tinh tren moi ung vien ok) — cong chi bo viec chay thanh vien."""
    tab, items, key, W0 = ctx["tab"], ctx["items"], ctx["key"], ctx["wx"][s]
    v = ctx["nen"][s]; vm = ctx["m01"][s]
    mems = [AZ.nap_pred(AZ.CD, zf), AZ.nap_pred(AZ.CD1, a1t)]
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in mems], 0)
    add = TV.he_so(tab, lv, ok, mems); okg = ok & (pv >= g)
    new = ctx["wnew"]
    pw = np.array([float(vm[i][t, 0]) if (i in vm and t < len(vm[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lw = A1._lg(pw); okw = (pw > 2e-4) & ~np.isnan(new) & ~tab["vi"]
    addw = wx.them(tab, new, lw, okw); okwg = okw & (pw >= G) if wcong else okw
    out, n = {}, {"vi": 0, "vi_chay": 0, "en": 0, "en_chay": 0}
    for i, sc in W0.items():
        it = items.get(i)
        if is_nat(it, "vi"):
            r = np.asarray(v[i], np.float32).copy(); r[:, 0], k = wx.ap_dung(r[:, 0].copy(), None, i, key, lv, add, okg); out[i] = r
            n["vi"] += 1; n["vi_chay"] += k
        elif is_nat(it, "en"):
            r = np.asarray(vm[i], np.float32).copy(); r[:, 0], k = wx.ap_dung(r[:, 0].copy(), None, i, key, lw, addw, okwg); out[i] = r
            n["en"] += 1; n["en_chay"] += k
        else:
            out[i] = np.asarray(sc, np.float32)
    return out, n


def cot_xoa(s, g, ctx):
    """cot 1 = x0.gop tren m01_nen_vi_<s> (z hang so tinh tren ung vien >= 0,02 nhu ban goc), chi doi dinh co p nen cot 1 >= g."""
    tab, P, key = ctx["x0tab"], ctx["x0P"], ctx["x0key"]
    v = ctx["m01"][s]
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = X0.lg(pv); that = tab["real"] & (pv >= X0.SAN)
    Z = np.full(len(pv), np.nan)
    for vi in (True, False):
        L = tab["vi"] == vi; ref = that & L & ~(tab["vss"] & vi)
        z2 = X0.z_theo_fold(P["a2z"], lv, ref, tab["fold"])
        Z[L] = z2[L] if vi else (0.5 * (X0.z_theo_fold(P["a1"], lv, ref, tab["fold"]) + z2))[L]
    out, n = {}, 0
    for i, sc in v.items():
        s_ = np.asarray(sc, np.float32).copy()
        if i in tab["wav"]:
            c0 = s_[:, 1].copy(); nc = c0.copy(); D = X0.dinh(c0); Ds = set(D.tolist())
            for t in D:
                k = key.get((i, int(t)))
                if k is None or np.isnan(Z[k]) or c0[t] < g:
                    continue
                p = 1 / (1 + np.exp(-(lv[k] + X0.LAM * Z[k]))); nc[t] = p; n += 1
                for d in (-1, 1):
                    if 0 <= t + d < len(nc) and (t + d) not in Ds:
                        nc[t + d] = min(c0[t + d] * p / c0[t], p)
            s_[:, 1] = nc
        out[i] = s_
    return out, n


def maxd(a, b, col, ids=None):
    ids = ids if ids is not None else b.keys()
    return max(float(np.abs(np.asarray(a[i], np.float32)[:, col] - np.asarray(b[i], np.float32)[:, col]).max()) for i in ids)


def gop(a) -> None:
    tab = ld(os.path.join(A1.CD, "ung.pkl")); items = C.items_nat()
    ctx = dict(tab=tab, items=items, key={(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}, wnew=wx._nap("", len(tab["id"])),
               nen={s: ld(os.path.join(C.OOF_DIR, f"{s}.pkl")) for s in a.seeds}, m01={s: ld(os.path.join(C.OOF_DIR, f"m01_nen_vi_{s}.pkl")) for s in a.seeds},
               wx={s: ld(os.path.join(C.OOF_DIR, f"q02_wx_{s}.pkl")) for s in a.seeds},
               x0tab=ld(os.path.join(X0.CD, "ung.pkl")), x0P=np.load(os.path.join(X0.CD, "pred.npz")))
    ctx["x0key"] = {(i, int(t)): k for k, (i, t) in enumerate(zip(ctx["x0tab"]["id"], ctx["x0tab"]["t"]))}
    ok = True
    for s in a.seeds:
        # KIEM: cong tat (g 0, W khong cong, X0 0,02) phai trung ban da cham
        k0, _ = cot_ghep(s, "_bag3", "_bag3", False, 0.0, ctx)
        ref = ld(os.path.join(C.OOF_DIR, f"q02_zwx_bag3_{s}.pkl")); w0 = ctx["wx"][s]
        en = [i for i in w0 if is_nat(items.get(i), "en")]
        k16 = ld(save("_kiem", k0)); d1 = maxd(k16, ref, 0); d2 = maxd(k16, w0, 0, en)
        x, nx = cot_xoa(s, X0.SAN, ctx); d3 = maxd(ld(save("_kiem", x)), ld(os.path.join(C.OOF_DIR, f"q03x0_{s}.pkl")), 1)
        k_ok = set(k0) == set(ref) and max(d1, d2, d3) <= 1e-3
        ok &= k_ok
        print(f"KIEM {s}: zwx_bag3 cot0 max|Δ| {d1:.2e}, W en cot0 {d2:.2e}, q03x0 cot1 {d3:.2e} (x0 doi {nx} dinh) -> {'DAT' if k_ok else 'BAI'}", flush=True)
        if not k_ok:
            continue
        x, nx = cot_xoa(s, G, ctx); print(f"x0g10 {s}: doi {nx} dinh cot 1 -> {save(f'x0g10_{s}', x)}", flush=True)
        for c, (zf, a1t, wc, _) in CFG.items():
            o, n = cot_ghep(s, zf, a1t, wc, G, ctx)
            print(f"{c} {s}: {n} -> {save(f'{c}_{s}', o)}", flush=True)
    os.remove(os.path.join(OO, "_kiem.pkl"))
    print("KIEM_DAT" if ok else "KIEM_BAI"); sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- RTF (phuong phap q12)
def q12():
    sp = importlib.util.spec_from_file_location("q12bao", os.path.join(HERE, "..", "q12_rtf_bag", "bao.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


POP = (("vi mọi tệp", lambda q: q["lang"] == "vi"), ("vi thật", lambda q: q["lang"] == "vi" and q["that"]),
       ("en mọi tệp", lambda q: q["lang"] == "en"), ("en thật", lambda q: q["lang"] == "en" and q["that"]))
# cau hinh RTF: (so seed A1, so seed Zip, cong W, nguong X0); q12_K1..3 = tai lap N1112_RTF_BAG2 (K1 = ban 1 seed REF)
RCFG = {"q12_K1": (1, 1, False, 0.02), "q12_K2": (2, 2, False, 0.02), "q12_K3": (3, 3, False, 0.02),
        **{c: (NK[a1t], NK[zf], wc, xg) for c, (zf, a1t, wc, xg) in CFG.items()}}


def rtf(a) -> None:
    B = q12(); x4, t4 = B.nap("xlsr", 4), B.nap("tv", 4); mi = t4["micro"]
    R4 = [B.cau_hinh(x4, t4, 0, l) for l in range(len(x4["laps"]))]
    nen = float(np.mean([np.mean([r[i]["nen"]["S-b"] for i in x4["files"]]) for r in R4]))
    V0 = ld(os.path.join(C.OOF_DIR, "vft4v.pkl")); VS = ld(os.path.join(C.OOF_DIR, "m01_nen_vi_vft4v.pkl"))
    cp = lambda nm, n: B.chiphi(mi, nm, n, 0)  # noqa: E731
    Q = []
    for lang, st in (("vi", "natvi"), ("en", "naten")):
        for e in json.load(open(f"{B.K}/data_labels/v6/{st}/manifest.json", encoding="utf-8")):
            m = e["meta"]; i = e["id"]
            if e["cfg"] != "goc" or m.get("source") == "vss" or m.get("lockbox") or i not in V0 or i not in VS:
                continue
            c0 = np.asarray(V0[i])[:, 0] if lang == "vi" else np.asarray(VS[i])[:, 0]; c1 = np.asarray(VS[i])[:, 1]
            D = B.dinh(c0); ng, na = int((c0[D] >= G).sum()), len(D); nx = {x: len(B.dinh(c1, x)) for x in (0.02, 0.1)}
            d = len(c0) * 0.02; q = dict(lang=lang, that=not m.get("level2"), d=d)
            for c, (ka, kz, wc, xg) in RCFG.items():
                if lang == "vi":
                    q[c] = (ka * cp("a1", ng) + kz * cp("zf", ng) + cp("zf", nx[xg])) / d
                else:
                    q[c] = (cp("a1", ng if wc else na) + cp("a1", nx[xg]) + cp("zf", nx[xg])) / d
            Q.append(q)
    res = {"nen_Sb": nen, "N": {}, "cfg": {}}
    for nm, fil in POP:
        qs = [q for q in Q if fil(q)]; res["N"][nm] = len(qs)
        for c in RCFG:
            x = np.array([q[c] for q in qs])
            res["cfg"].setdefault(c, {})[nm] = (nen + x.mean(), nen + np.percentile(x, 90))
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "rtf.json"), "w"), ensure_ascii=False, indent=1)
    tom = json.load(open(os.path.join(HERE, "..", "q12_rtf_bag", "out", "tom.json")))
    for k in (1, 2, 3):
        old = tom[f"vi goc không VSS (mọi tệp, thước (b))|S-b|{k}"]; new = res["cfg"][f"q12_K{k}"]["vi mọi tệp"]
        print(f"tai lap q12 K{k} vi moi tep: {new[0]:.4f} ({new[1]:.4f}) vs N1112 {old[0]:.4f} ({old[1]:.4f})")
    for c in RCFG:
        print(c, " | ".join(f"{nm} {v[0]:.4f} ({v[1]:.4f})" for nm, v in res["cfg"][c].items()))


# ---------------------------------------------------------------- chat luong
def arms():
    return [REF] + [(c.upper(), BOUND.replace("{c}", c)) for c in CFG]


def bao(a) -> None:
    wx.BAND = ()                                                         # chi 0,5 %
    os.makedirs(OUT, exist_ok=True)
    for s in a.seeds:
        for nm, b in arms():
            bb = b.format(s=s); p = os.path.join(OUT, f"bd_{bb}.json")
            if os.path.exists(p):
                continue
            R = wx.do_bound(bb, {"A2X"})
            json.dump({"fold": R["fold"], **{lg: {k: v for k, v in R[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}},
                      open(p, "w"))
            print(f"{nm} {s}: vi 7a {R[('A2X', 0.005, 'vi')]['7a']:.4f} -> {p}", flush=True)
    if a.md:
        md(a)


MET = (("7a", "vi"), ("vg", "vi"), ("7b", "vi"), ("7b", "en"), ("10g", "vi"), ("10g", "en"), ("10x", "vi"), ("10x", "en"))


def cong(B, c, S) -> dict:
    d = lambda m, lg: [B[(c, s)][lg][m] - B[("REF", s)][lg][m] for s in S]  # noqa: E731
    a7 = d("7a", "vi")
    return {"7a vi TB ≥ +0,003": np.mean(a7) >= 0.003, "7a vi ≥ 2/3 seed không thấp hơn": sum(x >= 0 for x in a7) >= 2,
            "vu oan (b) ghép tổng ≤ +1": sum(d("vg", "vi")) <= 1,
            **{f"7b {lg} TB ≥ −0,01": np.mean(d("7b", lg)) >= -0.01 for lg in ("vi", "en")},
            **{f"Req 10 {'ghép' if m == "10g" else 'xoá'} {lg} TB ≥ −0,005": np.mean(d(m, lg)) >= -0.005 for m in ("10g", "10x") for lg in ("vi", "en")}}


def md(a) -> None:
    S = a.seeds
    B = {(nm, s): json.load(open(os.path.join(OUT, f"bd_{b.format(s=s)}.json"))) for nm, b in arms() for s in S}
    R = json.load(open(os.path.join(OUT, "rtf.json")))
    print(json.dumps({f"{k[0]}|{k[1]}": {lg: {m: v[lg][m] for m in ("7a", "7b", "10g", "10x", "vg", "v03", "nt")} for lg in ("vi", "en")} for k, v in B.items()},
                     ensure_ascii=False), file=open(os.path.join(OUT, "chatluong.json"), "w"))
    f = lambda x: f"{x:.4f}"  # noqa: E731
    L = ["| cấu hình | RTF S-b vi mọi tệp TB (p90) | en mọi tệp TB (p90) | vi thật TB (p90) | en thật TB (p90) | cổng RTF (vi & en ≤ 0,060) |", "|---|---|---|---|---|---|"]
    RT = {}
    for c in ["q12_K1"] + list(CFG):
        r = R["cfg"][c]; RT[c] = r["vi mọi tệp"][0] <= 0.060 and r["en mọi tệp"][0] <= 0.060
        L.append(f"| {'REF (1 seed)' if c == 'q12_K1' else c.upper()} | " + " | ".join(f"{f(r[p][0])} ({f(r[p][1])})" for p in ("vi mọi tệp", "en mọi tệp", "vi thật", "en thật"))
                 + f" | {'ĐẠT' if RT[c] else 'BẠI'} |")
    L += ["", "| cấu hình | seed | 7a vi | vu oan (b) ghép | 7b vi | 7b en | R10 ghép vi | R10 ghép en | R10 xoá vi | R10 xoá en |", "|---|---|---|---|---|---|---|---|---|---|"]
    for nm, _ in arms():
        for s in S:
            x = B[(nm, s)]
            cells = []
            for m, lg in MET:
                v, r = x[lg][m], B[("REF", s)][lg][m]
                cells.append((str(v) if m == "vg" else f"{v:.3f}") + ("" if nm == "REF" else f" ({v - r:+d})" if m == "vg" else f" ({v - r:+.3f})"))
            L.append(f"| {nm} | {s} | " + " | ".join(cells) + " |")
        L.append(f"| {nm} | **TB** | " + " | ".join((str(sum(B[(nm, s)][lg][m] for s in S)) + " (tổng)") if m == "vg" else f"**{np.mean([B[(nm, s)][lg][m] for s in S]):.4f}**" for m, lg in MET) + " |")
    L += ["", "| cấu hình | " + " | ".join(cong(B, "C1", S)) + " | RTF | **NHẬN** | 7a vi TB / seed ≥ 0,80 | báo P0 |", "|---|" + "---|" * (len(cong(B, "C1", S)) + 4)]
    nhan = []
    for c in CFG:
        g = cong(B, c.upper(), S); ok = all(g.values()) and RT[c]
        a7 = [B[(c.upper(), s)]["vi"]["7a"] for s in S]; p0 = np.mean(a7) >= 0.80 and sum(x >= 0.80 for x in a7) >= 2
        if ok:
            nhan.append((np.mean(a7), R["cfg"][c]["vi mọi tệp"][0], c))
        L.append(f"| {c.upper()} | " + " | ".join("✅" if v else "❌" for v in g.values()) + f" | {'✅' if RT[c] else '❌'} | **{'ĐẠT' if ok else 'BẠI'}** | {np.mean(a7):.4f} / {sum(x >= 0.80 for x in a7)}/3 | {'7a vi ĐẠT P0' if p0 else 'chưa'} |")
    ch = sorted(nhan, key=lambda t: (-round(t[0], 6), t[1]))
    L += ["", f"**Chọn:** {ch[0][2].upper() + f' (7a vi TB {ch[0][0]:.4f}, RTF vi {ch[0][1]:.4f})' if ch else 'KHÔNG cấu hình nào qua cổng ⇒ giữ bản 1 seed ZW+X0+W+X (G1)'}"]
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", a.md)


def selftest() -> None:
    c = np.full(20, 1e-3, np.float32); c[5] = 0.05; c[12] = 0.3
    assert X0.dinh(c).tolist() == [5, 12] and X0.dinh(c, 0.1).tolist() == [12]
    assert RCFG["c5"] == (3, 1, True, 0.1) and RCFG["c6"] == (1, 3, True, 0.1) and RCFG["c1"] == (2, 2, False, 0.02)
    print("q14 selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seeds", nargs="+", default=list(SEEDS)); ap.add_argument("--md")
    a = ap.parse_args()
    {"gop": gop, "rtf": rtf, "bao": bao, "md": md, "selftest": lambda a: selftest()}[a.cmd](a)
