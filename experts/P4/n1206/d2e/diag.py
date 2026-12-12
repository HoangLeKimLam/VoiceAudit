# -*- coding: utf-8 -*-
"""D2E 06/12 — chan doan bao hoa cot xoa (CHAY TRONG CAY VA_i8du, chi doc). Nguong = thuoc cuoi (Ctx9, PHAN_VI higher, bo VSS, b1 @ 0,5 %).
Moc xoa: nhu on_dinh_2011/od.py (joint cua thao tac xoa); dinh moc = max cot 1 trong +-0,5 s.
Nguon goc bao hoa: o khung dinh moc, gia tri nen vao (q06i8d_zw_<s>q vi / q06i8d_<s> en, cot 1) co == 1,0 khong; khung co phai ung vien H6 (+-2) khong.
  python experts/P4/n1206/d2e/diag.py --bound gt_p4_w6b2m3_{s}_ns005 [--oof h6w6b2m3]"""
from __future__ import annotations

import argparse
import ast
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from v6.boundary import fuse9 as F9, fusion as F  # noqa: E402

SEEDS, W = ("vft4v", "vft4vs1", "vft4vs2"), 25
OOF = os.path.join(KHO, "experts", "P4", "oof")


def moc_xoa(items, ids):
    out = {}
    for i in ids:
        if items[i]["real"]:
            continue
        e = items[i]["meta"].get("edits") or []
        for x in (ast.literal_eval(e) if isinstance(e, str) else e):
            if (str(x.get("op", "")).startswith("xoa") or x.get("sub") == "cat_bo") and x.get("joint") is not None:
                out.setdefault(i, []).append(int(round(x["joint"] / 0.02)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bound", required=True); ap.add_argument("--oof", default="")
    a = ap.parse_args()
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    tab = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1113_h6i8", "ung.pkl"), "rb"))
    key = {(i, int(t)) for i, t in zip(tab["id"], tab["t"])}
    print(f"## `{a.bound}`\n")
    print("| nền | lg | n mốc | ngưỡng 5 fold | mốc == 1,0 | mốc == max | mốc hoà ngưỡng | mốc ≥ ngưỡng | giá trị phân biệt ≥ ngưỡng min (mốc) | tệp thật max == 1,0 | "
          "dtype OOF / bound | mốc == 1,0: nền vào == 1,0 / khung ứng viên | logit float64 tại đỉnh mốc: trung vị; > 8,32 (fp16 → 1,0); > 9,21 (kẹp X0.lg); > 16,6 (float32 → 1,0); > 24,95 (σ(l/3) vẫn → 1,0) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SEEDS:
        b = a.bound.format(s=s)
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        th = ctx.th("b1", {i: ctx.mb[i][1] for i in ctx.real}, 0.005)
        raw = pickle.load(open(F9.D.tagged(F9.D.OOFP, b), "rb")); dtb = next(iter(raw.values())).dtype; del raw
        H = pickle.load(open(os.path.join(OOF, f"{a.oof}_{s}.pkl"), "rb")) if a.oof else None
        dto = next(iter(H.values())).dtype if H else "-"
        lp = os.path.join(KHO, "experts", "P4", "cache", "n1206_d2e", f"l_{s}.pkl"); LG = pickle.load(open(lp, "rb")) if os.path.exists(lp) else None
        vin = pickle.load(open(os.path.join(OOF, f"q06i8d_zw_{s}q.pkl"), "rb")); ein = pickle.load(open(os.path.join(OOF, f"q06i8d_{s}.pkl"), "rb"))
        gmax = max(float(ctx.PB[i][:, 1].max()) for i in ctx.ids)
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
        for lg, ids in sets.items():
            M = moc_xoa(ctx.items, ids); pk, tt, nv, ca, ll = [], [], [], [], []
            for i, fs in M.items():
                x = ctx.PB[i][:, 1]
                for f in fs:
                    lo, hi = max(0, f - W), min(len(x), f + W + 1)
                    if lo >= hi:
                        continue
                    k = lo + int(np.argmax(x[lo:hi])); pk.append(float(x[k])); tt.append(ctx.t(th, i))
                    src_in = vin if lg == "vi" else ein
                    nv.append(i in src_in and k < len(src_in[i]) and float(src_in[i][k, 1]) == 1.0)
                    ca.append(any((i, k + d) in key for d in (0, 1, -1, 2, -2)))
                    if LG is not None and i in LG:
                        ll.append(float(LG[i][k]))
            pk, tt, nv, ca = map(np.array, (pk, tt, nv, ca)); s1 = pk == 1.0
            thv = [th[(lg, f)] for f in range(5)]
            dist = len(set(pk[pk >= min(thv)].tolist()))
            rl = [i for i in ctx.real if ctx.lang[i] == lg]; r1 = np.mean([ctx.mb[i][1] == 1.0 for i in rl])
            print(f"| {s} | {lg} | {len(pk)} | {' / '.join(f'{v:.5f}' for v in thv)} | {s1.mean():.1%} | {np.mean(pk == gmax):.1%} (max {gmax:.5f}) | {np.mean(pk == tt):.1%} | "
                  f"{np.mean(pk >= tt):.3f} | {dist} | {r1:.1%} ({len(rl)}) | {dto} / {dtb} | {nv[s1].mean() if s1.any() else 0:.1%} / {ca[s1].mean() if s1.any() else 0:.1%} | "
                  + (f"{np.median(ll):.2f}; " + "; ".join(f"{np.mean(np.array(ll) > c):.1%}" for c in (8.318, 9.2102, 16.6, 24.95)) if ll else "-") + " |", flush=True)
        del ctx


if __name__ == "__main__":
    main()
