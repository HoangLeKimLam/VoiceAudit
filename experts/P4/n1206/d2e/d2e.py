# -*- coding: utf-8 -*-
"""D2E 06/12 (lanes/P4/moi_0612/BAO_D2E.md): A1R + bang chi tieu + cong cho cot xoa khong bao hoa h6w6b2m3n. CHAY TRONG CAY VA_i8du.
  a1r --s S   : giai_ma_hoc.hoc tren gt_p4_w6b2m3n_<S>_ns005 + gmh.do A1R -> cache/n1126_gmh/d2e/cuoi_A1R_<S>.json (nhu luoi_du.a1r)
  so --lg L   : nhu build.py so (s5b.chi, bootstrap tep 500, rng 0, that / sua lay rieng, nguong giu) cho NEN va D2E tren CUNG mau -> cache/n1206_d2e/so_<L>.json
  bao --diag M: bang thuoc cuoi (A2X, A2X + A1R) + so + cong dat truoc -> stdout"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
S3 = ("vft4v", "vft4vs1", "vft4vs2")
NEN, RA = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3n_{s}_ns005"
C4 = os.path.join(KHO, "experts", "P4", "cache"); GM = os.path.join(C4, "n1126_gmh"); TC = os.path.join(C4, "n1113_thuoc_cuoi"); LD = os.path.join(C4, "n1206_d2e")
KS = ("7a", "7b", "10", "11", "10P4", "11P4", "4")


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: RA.format(s=s); gmh.CD = os.path.join(GM, "d2e")
    print("A1R ->", GH.hoc(RA.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["A1R"]))


def so(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
    import on_dinh as OD
    import s5b
    R = {}
    for v, pat in (("nen", NEN), ("d2e", RA)):
        for s in S3:
            b = pat.format(s=s); o = OD.ghi_rec(b, OD.za1(b)); R[(v, s)] = [o[0.005][i] for i in o["sets"][a.lg]]
    ids = [r["id"] for r in R[("nen", S3[0])]]; assert all([r["id"] for r in x] == ids for x in R.values())
    real = np.array([r["expected"] == "01" for r in R[("nen", S3[0])]]); ir, ie = np.where(real)[0], np.where(~real)[0]
    rng = np.random.default_rng(0); bs = {(v, k): np.zeros(a.B) for v in ("nen", "d2e") for k in KS}
    for b in range(a.B):
        j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
        for v in ("nen", "d2e"):
            m = [s5b.chi([R[(v, s)][x] for x in j]) for s in S3]
            for k in KS:
                bs[(v, k)][b] = np.mean([q[k] for q in m])
    out = {"n_that": len(ir), "n_sua": len(ie)}
    for v in ("nen", "d2e"):
        g = [s5b.chi(R[(v, s)]) for s in S3]
        out[v] = {k: {"seed": [q[k] for q in g], "bs": bs[(v, k)].tolist()} for k in KS}
    json.dump(out, open(os.path.join(LD, f"so_{a.lg}.json"), "w")); print(a.lg, "xong", flush=True)


def bao(a) -> None:
    L = ["## Thước cuối (tự sinh, `d2e.py bao`)", ""]
    nen = {"A2X (GOC)": [json.load(open(os.path.join(TC, f"cuoi_{NEN.format(s=s)}.json"))) for s in S3],
           "A2X + A1R": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3]}
    ra = {"A2X (GOC)": [json.load(open(os.path.join(TC, f"cuoi_{RA.format(s=s)}.json"))) for s in S3],
          "A2X + A1R": [json.load(open(os.path.join(GM, "d2e", f"cuoi_A1R_{s}.json"))) for s in S3]}
    g2, d2, v2 = True, [], []
    for nh in nen:
        L += [f"Giải mã {nh}, TB 3 nền (Δ theo nền vft4v / s1 / s2):", "", "| lg | chỉ số | nền DU | D2E | Δ | Δ theo nền |", "|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for k in ("7a", "7b", "10g", "10x", "11g", "4"):
                x, y = (np.array([r[lg][k] for r in v[nh]]) for v in (nen, ra))
                L.append(f"| {lg} | {k} | {x.mean():.4f} | {y.mean():.4f} | {y.mean() - x.mean():+.4f} | {' / '.join(f'{d:+.4f}' for d in y - x)} |")
                if nh == "A2X + A1R" and k != "4":
                    ok = y.mean() >= x.mean() - 0.005; g2 &= ok; d2.append(f"{k} {lg} {y.mean() - x.mean():+.4f}{'' if ok else ' ❌'}")
            for k in ("vg", "v03"):
                x, y = (sum(r[lg][k] for r in v[nh]) for v in (nen, ra))
                L.append(f"| {lg} | {k} (tổng 3 nền) | {x} | {y} | {y - x:+d} | {' / '.join(f'{r2[lg][k] - r1[lg][k]:+d}' for r1, r2 in zip(nen[nh], ra[nh]))} |")
                if nh == "A2X + A1R" and k == "v03":
                    ok = y <= x + 1; g2 &= ok; v2.append(f"{lg} {x} → {y}{'' if ok else ' ❌'}")
        L.append("")
    L += ["## Bảng chỉ tiêu P0 (`s5b.chi`, A2X + A1R), bootstrap tệp 500 lần cùng mẫu cho nền và D2E", ""]
    S = {lg: json.load(open(os.path.join(LD, f"so_{lg}.json"))) for lg in ("vi", "en")}
    CT = {"7a": (0.80, 1), "7b": (0.65, 1), "10": (0.78, 1), "11": (0.80, 1), "10P4": (0.78, 1), "11P4": (0.80, 1), "4": (0.03, -1)}
    for lg in ("vi", "en"):
        L += [f"### {lg} — {S[lg]['n_that']} tệp thật, {S[lg]['n_sua']} tệp sửa", "",
              "| chỉ tiêu | cần | nền DU (TB 3) | KTC 90 % nền | P(đạt) nền | D2E (TB 3) | theo nền | KTC 90 % D2E | độ rộng | P(đạt) D2E | Δ (KTC 90 % cặp) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in KS:
            c, sg = CT[k]; x, y = (np.array(S[lg][v][k]["bs"]) for v in ("nen", "d2e")); px, py = (np.mean(S[lg][v][k]["seed"]) for v in ("nen", "d2e"))
            f = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}"); d = y - x
            L.append(f"| {k} | {'≤' if sg < 0 else '≥'} {f(c)} | {f(px)} | [{f(np.quantile(x, .05))}; {f(np.quantile(x, .95))}] | {np.mean(sg * (x - c) >= 0):.2f} | **{f(py)}** | "
                     f"{' / '.join(f(q) for q in S[lg]['d2e'][k]['seed'])} | [{f(np.quantile(y, .05))}; {f(np.quantile(y, .95))}] | {f(np.quantile(y, .95) - np.quantile(y, .05))} | "
                     f"{np.mean(sg * (y - c) >= 0):.2f} | {py - px:+.4f} [{np.quantile(d, .05):+.4f}; {np.quantile(d, .95):+.4f}] |")
        L.append("")
    e = np.array(S["en"]["d2e"]["7b"]["bs"]); lcb = float(np.quantile(e, .05)); g3 = lcb >= 0.647
    D = open(a.diag, encoding="utf-8").read() if a.diag else ""
    L += ["## Cổng (đặt trước, BAO_D2E.md)", "",
          "- (i) xem bảng chẩn đoán D2E ở trên (hoà ngưỡng en < 0,5 % VÀ == max en < 5 %, từng nền) — đánh giá trong báo cáo.",
          f"- (ii) 10 chỉ số A2X + A1R TB 3 nền ≥ nền − 0,005: {', '.join(d2)}; tệp thật bị báo (v03, tổng 3 nền) ≤ nền + 1: {', '.join(v2)} ⇒ **{'QUA' if g2 else 'TRƯỢT'}**",
          f"- (iii) cận dưới KTC 90 % 7b en = {lcb:.4f} (cần ≥ 0,647) ⇒ **{'QUA' if g3 else 'TRƯỢT'}**; P(đạt) 7b en {np.mean(e >= 0.65):.2f} "
          f"(nền {np.mean(np.array(S['en']['nen']['7b']['bs']) >= 0.65):.2f}); độ rộng KTC {np.quantile(e, .95) - np.quantile(e, .05):.4f} "
          f"(nền {np.quantile(S['en']['nen']['7b']['bs'], .95) - np.quantile(S['en']['nen']['7b']['bs'], .05):.4f})", ""]
    print("\n".join(L) + ("\n" + D if D else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["a1r", "so", "bao"]); ap.add_argument("--s", default="vft4v"); ap.add_argument("--lg", default="en")
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--diag", default="")
    a = ap.parse_args(); {"a1r": a1r, "so": so, "bao": bao}[a.cmd](a)
