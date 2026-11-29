# -*- coding: utf-8 -*-
"""q13: phan ra + tran tu out/do_<seed>.pkl.  python -m experts.P4.n1111.q13_req10_vi.ana"""
import os
import pickle
from collections import Counter

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
NHOM = ("ok", "lech_1mep", "lech_cap", "lech_khac", "lech_hai_cho", "nham", "mat_dong", "z05_1", "z025_05", "z0_025")


def nhom(b):
    if b["ok"]:
        return "ok"
    if b["hit"]:
        if b["hai_cho"]:
            return "lech_hai_cho"
        a, e, cap, _ = b["bx"]
        return "lech_cap" if cap else "lech_1mep" if e - a <= 0.55 else "lech_khac"
    if b["nham"]:
        return "nham"
    z = max(b["wS"], b["wT"]) / b["tg"]
    return "mat_dong" if z >= 1 else "z05_1" if z >= .5 else "z025_05" if z >= .25 else "z0_025"


def nap():
    return {s: pickle.load(open(os.path.join(D, f"do_{s}.pkl"), "rb")) for s in SEEDS if os.path.exists(os.path.join(D, f"do_{s}.pkl"))}


def bang_nhom(X):
    print("| nhóm | " + " | ".join(X) + " | TB % | trần (oracle sửa riêng nhóm) |\n|---|" + "---|" * (len(X) + 2))
    C = {s: Counter(nhom(b) for b in X[s]["bang"]) for s in X}
    N = {s: len(X[s]["bang"]) for s in X}
    for g in NHOM:
        tb = np.mean([C[s][g] / N[s] for s in X])
        tr = " / ".join(f"{(C[s]['ok'] + C[s][g]) / N[s]:.3f}" for s in X) if g != "ok" else ""
        print(f"| {g} | " + " | ".join(str(C[s][g]) for s in X) + f" | {100 * tb:.1f} | {tr} |")
    return C, N


def main():
    X = nap()
    for s, x in X.items():
        print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x["chi"].items()}, "n", len(x["bang"]))
    C, N = bang_nhom(X)
    # lech_1mep: mep con lai co dinh gan khong?
    print("\nlech_1mep — mep thieu: dinh c0 (>=0,02) cach moc <= 0,5 s / chieu cao so nguong don")
    for s, x in X.items():
        L = [b for b in x["bang"] if nhom(b) == "lech_1mep"]
        r = []
        for b in L:
            a, e, _, _ = b["bx"]; c = (a + e) / 2
            miss = "T" if abs(c - b["s"]) < abs(c - b["t"]) else "S"
            d, h = (b["dT"], b["hT"]) if miss == "T" else (b["dS"], b["hS"])
            r.append((d <= .5, h / b["tg"], b["L"], b["dur"], b["capor"] / b["tcap"] if b["tcap"] == b["tcap"] else np.nan, b["cap"][0] / b["tcap"]))
        r = np.array(r, float)
        if len(r):
            print(f"  {s}: n {len(r)}; co dinh <= 0,5 s {int(r[:, 0].sum())}; h/tg trung vi {np.median(r[:, 1]):.2f} (>=0,5: {int((r[:, 1] >= .5).sum())}); "
                  f"L trung vi {np.median(r[:, 2]):.2f} s; tep <= 20 s {int((r[:, 3] <= 20).sum())}; cap oracle >= nguong cap {int(np.nansum(r[:, 4] >= 1))}; cap tot nhat tep >= nguong {int((r[:, 5] >= 1).sum())}")
    # tran ung vien: dinh c0 / max(c0,c1) trong 0,5 s o CA HAI mep
    print("\nTrần tập ứng viên (mọi thao tác): có đỉnh ≥ 0,02 trong w ở CẢ HAI mép")
    for w in (.1, .25, .5):
        print(f"  w {w}: c0 " + " / ".join(f"{np.mean([b['dS'] <= w and b['dT'] <= w for b in x['bang']]):.3f}" for x in X.values())
              + " · max(c0,c1) " + " / ".join(f"{np.mean([b['dSm'] <= w and b['dTm'] <= w for b in x['bang']]):.3f}" for x in X.values()))
    print("  một mép (c0, 0,5 s): " + " / ".join(f"{np.mean([(b['dS'] <= .5) or (b['dT'] <= .5) for b in x['bang']]):.3f}" for x in X.values()))
    # R(7a) va kappa
    for s, x in X.items():
        B = x["bang"]; R = np.mean([b["hit"] for b in B]); k = np.mean([b["ok"] for b in B])
        print(f"  {s}: R(giao) {R:.3f}  R10 {k:.3f}  kappa {k / R:.3f}")
    # phan tang
    def tang(nm, f, bins):
        print(f"\n| {nm} | n (s0) | " + " | ".join(f"R10 {s}" for s in X) + " | R giao TB | % trượt |\n|---|---|" + "---|" * (len(X) + 2))
        miss_tot = np.mean([sum(not b["ok"] for b in x["bang"]) for x in X.values()])
        for lab, cond in bins:
            v = [[b for b in x["bang"] if cond(f(b))] for x in X.values()]
            if not v[0]:
                continue
            print(f"| {lab} | {len(v[0])} | " + " | ".join(f"{np.mean([b['ok'] for b in g]):.3f}" for g in v)
                  + f" | {np.mean([np.mean([b['hit'] for b in g]) for g in v]):.3f} | {100 * np.mean([sum(not b['ok'] for b in g) for g in v]) / miss_tot:.0f} |")
    tang("độ dài tệp", lambda b: b["dur"], [("< 8 s", lambda d: d < 8), ("8–16 s", lambda d: 8 <= d < 16), ("16–20 s", lambda d: 16 <= d <= 20), ("> 20 s", lambda d: d > 20)])
    tang("độ dài đoạn ghép", lambda b: b["L"], [("< 0,5 s", lambda d: d < .5), ("0,5–1", lambda d: .5 <= d < 1), ("1–2", lambda d: 1 <= d < 2), ("2–4", lambda d: 2 <= d < 4), ("≥ 4", lambda d: d >= 4)])
    tang("số thao tác ghép / tệp", lambda b: b["ng"], [("1", lambda d: d == 1), ("2", lambda d: d == 2), ("≥ 3", lambda d: d >= 3)])
    tang("tệp có xoá thật", lambda b: b["nx"], [("không", lambda d: d == 0), ("có", lambda d: d > 0)])
    tang("khoảng tới thao tác khác", lambda b: b["dgan"], [("không có", lambda d: d == np.inf), ("< 1 s", lambda d: d < 1), ("1–3 s", lambda d: 1 <= d < 3), ("≥ 3 s", lambda d: 3 <= d < np.inf)])
    tang("fade ms", lambda b: b["fade"], [(str(v), (lambda v: lambda d: d == v)(v)) for v in sorted({b["fade"] for b in X["vft4v"]["bang"]}, key=lambda z: (z is None, z))])
    tang("kiểu tệp", lambda b: b["kind"], [(str(v), (lambda v: lambda d: d == v)(v)) for v in sorted({b["kind"] for b in X["vft4v"]["bang"]})])
    tang("sub", lambda b: b["sub"], [(str(v), (lambda v: lambda d: d == v)(v)) for v in sorted({str(b["sub"]) for b in X["vft4v"]["bang"]})])
    tang("mép tệp (min(s, dur−t))", lambda b: min(b["s"], b["dur"] - b["t"]), [("< 0,3 s", lambda d: d < .3), ("0,3–1", lambda d: .3 <= d < 1), ("≥ 1", lambda d: d >= 1)])


if __name__ == "__main__":
    main()
