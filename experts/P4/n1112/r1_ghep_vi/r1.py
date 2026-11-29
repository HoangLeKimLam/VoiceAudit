# -*- coding: utf-8 -*-
"""r1_ghep_vi H1 (lanes/P4/nghien_cuu_1112/r1_ghep_vi.md §2-3): CASCADE tang 2 cho bag3. Giong C4 cua q14 (bag3 + G1 + cong W en + X0 0,1), nhung seed
s1, s2 cua A1 + Zipformer chi chay tren dinh vi qua G1 VA p chong 1 seed (vft + A1 s0 + Zip s0, cong thuc he_so) >= g; dinh duoi g giu diem chong 1 seed.
  rtf               -> out/rtf.json, chon g (luat dat truoc: g nho nhat trong LUOI co RTF S-b vi moi tep <= 0,057)
  gop --g G --seeds  -> oof/k_<s>.pkl (cot ghep); KIEM: g 0 phai trung q14 c4 cot 0
  bao --seeds [--md] -> do_bound @ 0,5 % A2X cho bound K (REF / C4 doc tu q14 out), bang + cong
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
from experts.P4.n1111.q02_req10_en import wx
from experts.P4.n1111.q06_rtf import thanh_vien as TV
from experts.P4.n1111.q14_rtf_cong import q14 as Q14

HERE = os.path.dirname(os.path.abspath(__file__))
OO, OUT = os.path.join(HERE, "oof"), os.path.join(HERE, "out")
SEEDS, G1 = Q14.SEEDS, Q14.G
LUOI, TRAN_CHON = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9), 0.057
W_LUOI = (2.0, 1.75, 1.5, 1.25, 1.0)          # H1b (dat 17:30, sau khi H1 bai RTF, truoc moi so chat luong): dai logit chong 1 seed [T - w, T + w)
BOUND = "gt_p4_r1k_{s}_ns005"


def tang(s: str, tab: dict, cache={}) -> tuple:
    """(lv, ok, add1, add3, p1) tren bang ung vien A1 cho nen <s>: add1 = chong 1 seed, add3 = bag3; p1 = sigmoid(lv + add1)."""
    if s not in cache:
        v = Q14.ld(os.path.join(C.OOF_DIR, f"{s}.pkl"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        m1 = [AZ.nap_pred(AZ.CD, ""), AZ.nap_pred(AZ.CD1, "")]; m3 = [AZ.nap_pred(AZ.CD, "_bag3"), AZ.nap_pred(AZ.CD1, "_bag3")]
        lv = A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in m1 + m3], 0)
        a1, a3 = TV.he_so(tab, lv, ok, m1), TV.he_so(tab, lv, ok, m3)
        cache[s] = (v, pv, lv, ok, a1, a3, 1 / (1 + np.exp(-(lv + a1))))
    return cache[s]


def nguong(s: str, tab: dict) -> float:
    """T = phan vi 99,5 % cua max logit chong 1 seed theo tep THAT vi khong VSS (~ nguong don dinh @ 0,5 %; chi dung tep that, khong nhan ghep)."""
    v, pv, lv, ok, a1, a3, p1 = tang(s, tab); l1 = lv + a1; r = ok & tab["vi"] & tab["real"] & ~tab["vss"]
    ids = tab["id"][r]; o = np.argsort(ids, kind="stable"); u, st = np.unique(ids[o], return_index=True)
    return float(np.percentile(np.maximum.reduceat(l1[r][o], st), 99.5))


def dai(s: str, tab: dict, g=None, w=None) -> np.ndarray:
    """mat na tang 2: H1 p1 >= g; H1b |l1 - T| < w (l1 in [T - w, T + w))."""
    v, pv, lv, ok, a1, a3, p1 = tang(s, tab)
    if w is None:
        return p1 >= g
    T = nguong(s, tab); l1 = lv + a1
    return (l1 >= T - w) & (l1 < T + w)


def cot(s: str, g, tab, key, items, w=None) -> tuple:
    """cot 0: vi = cascade; con lai = q14 c4 (en: W cong G1; tep khac giu)."""
    v, pv, lv, ok, a1, a3, p1 = tang(s, tab)
    t2 = dai(s, tab, g, w); add = np.where(t2, a3, a1); okg = ok & (pv >= G1)
    out = Q14.ld(os.path.join(Q14.OO, f"c4_{s}.pkl")); n = {"vi": 0, "dinh_g1": 0, "dinh_t2": int((okg & t2 & tab["vi"]).sum())}
    for i in out:
        if Q14.is_nat(items.get(i), "vi"):
            r = np.asarray(v[i], np.float32).copy(); r[:, 0], k = wx.ap_dung(r[:, 0].copy(), None, i, key, lv, add, okg); out[i] = r
            n["vi"] += 1; n["dinh_g1"] += k
    return out, n


def gop(a) -> None:
    tab = Q14.ld(os.path.join(A1.CD, "ung.pkl")); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    ok_all = True
    for s in a.seeds:
        k0, _ = cot(s, 0.0, tab, key, items); ref = Q14.ld(os.path.join(Q14.OO, f"c4_{s}.pkl"))
        d = Q14.maxd({i: np.asarray(x, np.float16) for i, x in k0.items()}, ref, 0); ok = set(k0) == set(ref) and d <= 1e-3; ok_all &= ok
        print(f"KIEM {s}: g 0 vs q14 c4 cot 0 max|Δ| {d:.2e} -> {'DAT' if ok else 'BAI'}", flush=True)
        if not ok:
            continue
        o, n = cot(s, a.g, tab, key, items, a.w)
        print(f"k {s} g {a.g} w {a.w} (T {nguong(s, tab):.3f}): {n} -> {luu(f'k_{s}', o)}", flush=True)
    print("KIEM_DAT" if ok_all else "KIEM_BAI"); sys.exit(0 if ok_all else 1)


def luu(name, out):
    os.makedirs(OO, exist_ok=True); p = os.path.join(OO, f"{name}.pkl")
    pickle.dump({i: np.asarray(v, np.float16) for i, v in out.items()}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return p


def rtf(a) -> None:
    """Phuong phap q14.rtf (q12): nen S-b + chi phi lo 4 luong that theo so dinh moi tep vi (OOF vft4v). Tang 2 = 2 seed x (A1 + Zip) tren n_g dinh."""
    B = Q14.q12(); x4, t4 = B.nap("xlsr", 4), B.nap("tv", 4); mi = t4["micro"]
    R4 = [B.cau_hinh(x4, t4, 0, l) for l in range(len(x4["laps"]))]
    nen = float(np.mean([np.mean([r[i]["nen"]["S-b"] for i in x4["files"]]) for r in R4]))
    cp = lambda nm, n: B.chiphi(mi, nm, n, 0)  # noqa: E731
    tab = Q14.ld(os.path.join(A1.CD, "ung.pkl")); key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    BW = {w: dai("vft4v", tab, w=w) for w in W_LUOI}
    V0, pv, lv, ok, a1, a3, p1 = tang("vft4v", tab); VS = Q14.ld(os.path.join(C.OOF_DIR, "m01_nen_vi_vft4v.pkl"))
    Q = []
    for e in json.load(open(f"{B.K}/data_labels/v6/natvi/manifest.json", encoding="utf-8")):
        m = e["meta"]; i = e["id"]
        if e["cfg"] != "goc" or m.get("source") == "vss" or m.get("lockbox") or i not in V0 or i not in VS:
            continue
        c0 = np.asarray(V0[i])[:, 0]; c1 = np.asarray(VS[i])[:, 1]
        D = [t for t in B.dinh(c0) if c0[t] >= G1]; nx = len(B.dinh(c1, 0.1)); d = len(c0) * 0.02
        kk = [key[(i, int(t))] if (i, int(t)) in key and ok[key[(i, int(t))]] else -1 for t in D]   # thieu du doan -> coi nhu chay (bi quan)
        pk = np.array([p1[k] if k >= 0 else 1.0 for k in kk]); bk = {w: int(sum(1 for k in kk if k < 0 or BW[w][k])) for w in W_LUOI}
        q = {"that": not m.get("level2"), "c4": (3 * cp("a1", len(D)) + 3 * cp("zf", len(D)) + cp("zf", nx)) / d}
        for g, n2 in [(g, int((pk >= g).sum())) for g in LUOI] + [(f"w{w}", bk[w]) for w in W_LUOI]:
            q[g] = (cp("a1", len(D)) + cp("zf", len(D)) + 2 * (cp("a1", n2) + cp("zf", n2)) + cp("zf", nx)) / d
        Q.append(q)
    res = {"nen_Sb": nen, "N": len(Q), "c4": {}, "g": {}}
    for nm, fil in (("vi mọi tệp", lambda q: True), ("vi thật", lambda q: q["that"])):
        qs = [q for q in Q if fil(q)]
        res["c4"][nm] = (nen + np.mean([q["c4"] for q in qs]), nen + np.percentile([q["c4"] for q in qs], 90))
        for g in list(LUOI) + [f"w{w}" for w in W_LUOI]:
            x = np.array([q[g] for q in qs]); res["g"].setdefault(str(g), {})[nm] = (nen + x.mean(), nen + np.percentile(x, 90))
    ch = [g for g in LUOI if res["g"][str(g)]["vi mọi tệp"][0] <= TRAN_CHON]
    res["chon"] = min(ch) if ch else None
    cw = [w for w in W_LUOI if res["g"][f"w{w}"]["vi mọi tệp"][0] <= TRAN_CHON]
    res["chon_w"] = max(cw) if cw else None; res["T"] = nguong("vft4v", tab)
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "rtf.json"), "w"), ensure_ascii=False, indent=1)
    print(f"tai lap C4 vi moi tep {res['c4']['vi mọi tệp'][0]:.4f} (q14 0,0703), vi that {res['c4']['vi thật'][0]:.4f} (q14 0,0410)")
    for g in LUOI:
        print(f"g {g}: " + " | ".join(f"{nm} {v[0]:.4f} (p90 {v[1]:.4f})" for nm, v in res["g"][str(g)].items()))
    for w in W_LUOI:
        print(f"H1b w {w}: " + " | ".join(f"{nm} {v[0]:.4f} (p90 {v[1]:.4f})" for nm, v in res["g"][f"w{w}"].items()))
    print(f"CHON g = {res['chon']} (luat: g nho nhat co RTF vi moi tep <= {TRAN_CHON}); H1b CHON w = {res['chon_w']} (w lon nhat co RTF <= {TRAN_CHON}), T vft4v {res['T']:.3f}")


def bao(a) -> None:
    wx.BAND = (); os.makedirs(OUT, exist_ok=True)
    for s in a.seeds:
        bb = BOUND.format(s=s); p = os.path.join(OUT, f"bd_{bb}.json")
        if not os.path.exists(p):
            R = wx.do_bound(bb, {"A2X"})
            json.dump({"fold": R["fold"], **{lg: {k: v for k, v in R[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}}, open(p, "w"))
    if a.md:
        md(a)


MET = (("7a", "vi"), ("vg", "vi"), ("v03", "vi"), ("7b", "vi"), ("7b", "en"), ("10g", "vi"), ("10g", "en"), ("10x", "vi"), ("10x", "en"), ("11g", "vi"), ("7a", "en"))


def md(a) -> None:
    S = a.seeds; qo = Q14.OUT
    arms = (("REF", os.path.join(qo, "bd_gt_p4_q02_zwxx0_{s}_ns005.json")), ("C4", os.path.join(qo, "bd_gt_p4_q14_c4_{s}_ns005.json")),
            ("K", os.path.join(OUT, "bd_" + BOUND + ".json")))
    B = {(nm, s): json.load(open(p.format(s=s))) for nm, p in arms for s in S}
    R = json.load(open(os.path.join(OUT, "rtf.json"))); g = R["chon"] if R["chon"] is not None else f"w{R['chon_w']}"
    d = lambda m, lg: [B[("K", s)][lg][m] - B[("REF", s)][lg][m] for s in S]  # noqa: E731
    a7 = d("7a", "vi"); rv = R["g"][str(g)]["vi mọi tệp"][0]
    cg = {"(1) 7a vi TB Δ ≥ +0,003": np.mean(a7) >= 0.003, "(1) không seed Δ < −0,005": min(a7) >= -0.005,
          "(2) vu oan ghép tổng ≤ REF+1": sum(d("vg", "vi")) <= 1, "(2) vu oan 03 tổng ≤ REF+1": sum(d("v03", "vi")) <= 1,
          **{f"(3) 7b {lg} TB ≥ −0,01": np.mean(d("7b", lg)) >= -0.01 for lg in ("vi", "en")},
          **{f"(3) Req 10 {'ghép' if m == '10g' else 'xoá'} {lg} TB ≥ −0,005": np.mean(d(m, lg)) >= -0.005 for m in ("10g", "10x") for lg in ("vi", "en")},
          "(3) Req 11 vi TB ≥ −0,005": np.mean(d("11g", "vi")) >= -0.005, "(4) RTF vi ≤ 0,060 & en ≤ 0,060": rv <= 0.060 and json.load(open(os.path.join(qo, "rtf.json")))["cfg"]["c4"]["en mọi tệp"][0] <= 0.060}
    k7 = [B[("K", s)]["vi"]["7a"] for s in S]
    dat = np.mean(k7) >= 0.80 and sum(x >= 0.80 for x in k7) >= 2 and all(B[("K", s)]["vi"]["vg"] <= B[("REF", s)]["vi"]["vg"] for s in S)
    L = [f"# N1112 R1 GHÉP VI — H1 cascade tầng 2 cho bag3 (cổng {g}, T vft4v {R['T']:.3f})", "",
         f"RTF S-b (phương pháp q12/q14, 4 luồng thật): vi mọi tệp **{rv:.4f}** (p90 {R['g'][str(g)]['vi mọi tệp'][1]:.4f}), vi thật {R['g'][str(g)]['vi thật'][0]:.4f}; "
         f"C4 tái lập {R['c4']['vi mọi tệp'][0]:.4f}; REF 0,0479. en = C4 0,0377.", "",
         "| cổng tầng 2 (g = p chồng 1 seed ≥ g; w = logit trong T ± w) | " + " | ".join(R["g"]) + " |", "|---|" + "---|" * len(R["g"]),
         "| RTF vi mọi tệp | " + " | ".join(f"{v['vi mọi tệp'][0]:.4f}" for v in R["g"].values()) + " |",
         "| RTF vi thật | " + " | ".join(f"{v['vi thật'][0]:.4f}" for v in R["g"].values()) + " |", "",
         "| arm | seed | " + " | ".join(f"{m} {lg}" for m, lg in MET) + " |", "|---|---|" + "---|" * len(MET)]
    for nm, _ in arms:
        for s in S:
            x = B[(nm, s)]; r = B[("REF", s)]
            L.append(f"| {nm} | {s} | " + " | ".join((f"{x[lg][m]}" + ("" if nm == "REF" else f" ({x[lg][m] - r[lg][m]:+d})")) if m in ("vg", "v03")
                                                    else (f"{x[lg][m]:.3f}" + ("" if nm == "REF" else f" ({x[lg][m] - r[lg][m]:+.3f})")) for m, lg in MET) + " |")
        L.append(f"| {nm} | **TB** | " + " | ".join(f"{sum(B[(nm, s)][lg][m] for s in S)} (tổng)" if m in ("vg", "v03") else f"**{np.mean([B[(nm, s)][lg][m] for s in S]):.4f}**" for m, lg in MET) + " |")
    L += ["", "| cổng H1 | kết quả |", "|---|---|"] + [f"| {k} | {'✅' if v else '❌'} |" for k, v in cg.items()]
    L += ["", f"**H1: {'NHẬN' if all(cg.values()) else 'BẠI'}** · 7a vi K = {' / '.join(f'{x:.3f}' for x in k7)} · TB {np.mean(k7):.4f} · "
          f"{sum(x >= 0.80 for x in k7)}/3 seed ≥ 0,80 ⇒ **7a vi {'ĐẠT' if dat and all(cg.values()) else 'CHƯA ĐẠT'}** (luật q01 §6)."]
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def selftest() -> None:
    assert min(g for g in LUOI) > 0 and TRAN_CHON < 0.060
    a1 = np.array([0.0, 1.0]); a3 = np.array([5.0, 6.0]); p1 = np.array([0.2, 0.9])
    assert np.where(p1 >= 0.5, a3, a1).tolist() == [0.0, 6.0]
    print("r1 selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--seeds", nargs="+", default=list(SEEDS))
    ap.add_argument("--g", type=float); ap.add_argument("--w", type=float); ap.add_argument("--md")
    a = ap.parse_args()
    {"gop": gop, "rtf": rtf, "bao": bao, "md": md, "selftest": lambda a: selftest()}[a.cmd](a)
