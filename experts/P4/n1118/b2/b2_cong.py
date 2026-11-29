# -*- coding: utf-8 -*-
"""B2 — cong DAT TRUOC (lanes/P4/moi_1116/BAO_B2.md, viet 20/11 17:40 truoc khi co so).
  nat : muc 1-4 (thuoc cuoi 3 nen + bootstrap gop cot xoa en) -> them vao --md, cache/n1120_b2/{QUA_NAT|TRUOT_NAT}
  tt  : muc 5-7 (bo thuc te bao_kv nen vft4v; tt_rows_goc18 = ung vien FBGE_FTBE, tt_rows_w6b2) -> them vao --md, cache/n1120_b2/{QUA|TRUOT}"""
from __future__ import annotations

import argparse
import ast
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1120_b2"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
VONG = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong"); S3 = ("vft4v", "vft4vs1", "vft4vs2")
UV, W6, MOI = "p4_ge_fbgme3f3", "p4_w6be", "p4_w6b2be"; TTN, TEN = "w6b2", "B2"   # 21/11: --moi / --tt / --cd / --ten cho B3


def ghi(md, L, qua, ten):
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    for f in (f"QUA{ten}", f"TRUOT{ten}"):
        p = os.path.join(CD, f)
        if os.path.exists(p):
            os.remove(p)
    open(os.path.join(CD, f"{'QUA' if qua else 'TRUOT'}{ten}"), "w").write("\n".join(L))


def boot_en(B=3000, Q=0.005, W=25) -> tuple:
    from v6.boundary import detect as D
    items = D.load_items(); lang = lambda it: str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]  # noqa: E731
    OB = {(a, s): pickle.load(open(D.tagged(D.OOFP, f"gt_{a}_{s}_ns005"), "rb")) for a in (UV, MOI) for s in S3}
    ob0 = OB[(UV, "vft4v")]
    ids = [i for i, it in items.items() if it["set"] == "v6naten" and it["cfg"] == "goc" and i in ob0]
    real = [i for i in ids if items[i]["real"]]; moc = {}
    for i in ids:
        if items[i]["real"]:
            continue
        e = items[i]["meta"].get("edits") or []; e = ast.literal_eval(e) if isinstance(e, str) else e
        fs = [int(round(x["joint"] / 0.02)) for x in e if (str(x.get("op", "")).startswith("xoa") or x.get("sub") == "cat_bo") and x.get("joint") is not None]
        fs = [f for f in fs if 0 <= f < len(ob0[i]) + W]
        if fs:
            moc[i] = fs
    pos = list(moc); Fr = np.array([items[i]["fold"] for i in real]); Fp = np.array([items[i]["fold"] for i in pos])
    DA = {}
    for k, ob in OB.items():
        DA[k] = (np.array([float(ob[i][:, 1].max()) for i in real]),
                 np.array([max(float(ob[i][max(0, f - W):f + W + 1, 1].max()) for f in moc[i] if len(ob[i][max(0, f - W):f + W + 1, 1])) for i in pos]))

    def rate(k, w):
        mx, pk = DA[k]; th = np.array([np.quantile(np.repeat(mx[Fr != f], w[Fr != f]), 1 - Q, method="higher") for f in range(5)])
        return (pk >= th[Fp]).mean()
    rng = np.random.default_rng(0); RR = rng.integers(0, len(real), (B, len(real))); o = np.zeros(B)
    for b in range(B):
        w = np.bincount(RR[b], minlength=len(real)); o[b] = np.mean([rate((MOI, s), w) - rate((UV, s), w) for s in S3])
    return float(np.mean(o > 0)), float(o.mean()), float(o.std())


def nat(a) -> None:
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_gt_{nm}_{s}_ns005.json"))) for nm in (UV, W6, MOI) for s in S3}
    m = lambda nm, lg, k: float(np.mean([R[(nm, s)][lg][k] for s in S3]))  # noqa: E731
    vu = lambda nm, lg: sum(R[(nm, s)][lg]["vg"] + R[(nm, s)][lg]["v03"] for s in S3)  # noqa: E731
    p, mu, sd = boot_en()
    ok = [("1. 7b en TB ≥ ứng viên + 0,02 VÀ ≥ W6 − 0,01", m(MOI, "en", "7b") >= m(UV, "en", "7b") + 0.02 and m(MOI, "en", "7b") >= m(W6, "en", "7b") - 0.01,
           f"{m(MOI, 'en', '7b'):.4f} (ứng viên {m(UV, 'en', '7b'):.4f}, W6 {m(W6, 'en', '7b'):.4f}); theo nền " + " / ".join(f"{R[(MOI, s)]['en']['7b']:.3f}" for s in S3)),
          ("2. 7a vi, 7a en ≥ −0,005", min(m(MOI, lg, "7a") - m(UV, lg, "7a") for lg in ("vi", "en")) >= -0.005,
           ", ".join(f"{lg} {m(MOI, lg, '7a') - m(UV, lg, '7a'):+.4f}" for lg in ("vi", "en"))),
          ("3. vu oan vi / en (vg + v03, tổng 3 nền) ≤ +1", all(vu(MOI, lg) - vu(UV, lg) <= 1 for lg in ("vi", "en")),
           ", ".join(f"{lg} {vu(UV, lg)} → {vu(MOI, lg)}" for lg in ("vi", "en"))),
          ("4. ổn định: bootstrap gộp 3 nền cột xoá en P(Δ>0) ≥ 0,90", p >= 0.90, f"P {p:.3f}, Δ {mu:+.3f} ± {sd:.3f}")]
    qua = all(o for _, o, _ in ok)
    L = ["", f"**Cổng natvi {TEN} (đặt trước, BAO_{TEN}.md): {MOI} − FBGME3_FTBE3**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
        [f"- (báo thêm) 7b vi {m(MOI, 'vi', '7b') - m(UV, 'vi', '7b'):+.4f}; 10g vi {m(MOI, 'vi', '10g') - m(UV, 'vi', '10g'):+.4f}; 11g en {m(MOI, 'en', '11g') - m(UV, 'en', '11g'):+.4f}",
         "", f"⇒ **{TEN} natvi: {'QUA' if qua else 'TRƯỢT'}**", ""]
    ghi(a.md, L, qua, "_NAT")


def tt(a) -> None:
    from scipy.stats import binomtest
    O = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
    R0 = json.load(open(os.path.join(VONG, "tt_rows_goc18.json"))); R1 = json.load(open(os.path.join(VONG, f"tt_rows_{TTN}.json")))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]
    cell = lambda k, j: (R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None  # noqa: E731
    def get(bo, j):
        c = cell(f"{bo}|FBGE_FTBE", j); return c
    cl, ic = get("p4_catlang_B", 7), get("p4_that_ngoai_icsi", 7)
    gop = {}
    for j, nm in enumerate(O):
        a0 = a1 = n = up = dn = 0
        for k in keys:
            c = cell(k, j)
            if not c:
                continue
            (x1, _), (x0, nn) = c; a0 += x0; a1 += x1; n += nn; up += x1 > x0; dn += x1 < x0
        gop[nm] = (a0, a1, n, up, dn)
    a0, a1, n, up, dn = gop["en xoa"]; p_xoa = binomtest(up, up + dn, 0.5, alternative="greater").pvalue if up + dn else 1.0
    vu_ok = all((gop[f"{lg} vu oan"][1] / gop[f"{lg} vu oan"][2] - gop[f"{lg} vu oan"][0] / gop[f"{lg} vu oan"][2]) <= 0.01 and gop[f"{lg} vu oan"][1] / gop[f"{lg} vu oan"][2] <= 0.03 for lg in ("vi", "en"))
    tut = []
    for k in keys:
        for j, nm in enumerate(O):
            c = cell(k, j)
            if c and "vu oan" not in nm:
                (x1, n1), (x0, n0) = c
                if x1 / n1 - x0 / n0 < -0.02 and x1 - x0 < -1:
                    tut.append(f"{k.split('|')[0]} {nm}: {x0}/{n0} → {x1}/{n1}")
    ok = [("5. catlang_B en vu oan ≤ 3/23, ICSI en vu oan ≤ 5/100", cl and ic and cl[0][0] <= 3 and ic[0][0] <= 5,
           f"catlang_B {cl[1][0]}/{cl[1][1]} → {cl[0][0]}/{cl[0][1]}; ICSI {ic[1][0]}/{ic[1][1]} → {ic[0][0]}/{ic[0][1]}" if cl and ic else "thiếu ô"),
          ("6a. gộp: xoá en tăng (kiểm dấu theo ô p ≤ 0,05)", p_xoa <= 0.05 and a1 > a0, f"{a0}/{n} → {a1}/{n}, ô tăng / giảm {up}/{dn}, p {p_xoa:.3f}"),
          ("6b. gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %", vu_ok,
           "; ".join(f"{lg} {gop[f'{lg} vu oan'][0]}/{gop[f'{lg} vu oan'][2]} → {gop[f'{lg} vu oan'][1]}/{gop[f'{lg} vu oan'][2]}" for lg in ("vi", "en"))),
          ("7. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut))]
    qua = all(o for _, o, _ in ok) and os.path.exists(os.path.join(CD, "QUA_NAT"))
    L = ["", f"**Cổng thực tế {TEN} (đặt trước, BAO_{TEN}.md): FBGE_FTBE với cột xoá _{TTN} − ứng viên** (nền vft4v, bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{TEN} (natvi + thực tế): {'QUA — đề nghị Long nhận' if qua else 'TRƯỢT'}**", ""]
    ghi(a.md, L, qua, "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "tt"]); ap.add_argument("--md", required=True)
    ap.add_argument("--moi", default=MOI); ap.add_argument("--tt", default=TTN); ap.add_argument("--cd", default=CD); ap.add_argument("--ten", default=TEN); a = ap.parse_args()
    MOI, TTN, CD, TEN = a.moi, a.tt, a.cd, a.ten; os.makedirs(CD, exist_ok=True)
    {"nat": nat, "tt": tt}[a.cmd](a)
