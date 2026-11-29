# -*- coding: utf-8 -*-
"""r5_vuoan req4: doc out/rec_<s>.pkl (tach.py) -> tach Req 4 (tep that bi bao 02 / 03, bo tep Constraint) theo kenh, vi (b) / (a) / VSS (c), en (a).
  python -m experts.P4.n1112.r5_vuoan.req4 [--md out/req4.md]   ·   selftest"""
from __future__ import annotations

import argparse
import os
import pickle
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
P4T = {"ghep", "xoa"}


def nhom(rec: dict, chon) -> dict:
    """Dem tren tep that duoc cham (exp 01, khong Constraint): n, bi bao, chi 03, 03 + kenh khac, chi kenh khac, ghep / xoa le."""
    z = [t for t in rec.values() if t["exp"] == "01" and not t["excl"] and chon(t)]
    c = Counter(n=len(z))
    for t in z:
        if t["final"] not in ("02", "03"):
            continue
        ty = {x["t"] for x in t["rows"]}
        c["bao"] += 1
        p4, khac = ty & P4T, ty - P4T
        c["chi03" if p4 and not khac else "03+khac" if p4 else "khac"] += 1
        if p4 == {"xoa"} and not khac:
            c["chi_xoa"] += 1
        if p4 == {"ghep"} and not khac:
            c["chi_ghep"] += 1
        if p4 == P4T and not khac:
            c["ghep+xoa"] += 1
        for k in khac:
            c["k:" + k] += 1
    return c


def tat(rec_off: dict, chon) -> dict:
    z = [t for t in rec_off.values() if t["exp"] == "01" and not t["excl"] and chon(t)]
    return {"n": len(z), "bao": sum(t["final"] in ("02", "03") for t in z)}


DONG = (("vi (b)", "b", lambda t: t["set"] == "v6natvi" and t["src"] != "vss"),
        ("vi (a)", "a", lambda t: t["set"] == "v6natvi"),
        ("vi (c) VSS @ ngưỡng (b)", "b", lambda t: t["set"] == "v6natvi" and t["src"] == "vss"),
        ("en (a)", "a", lambda t: t["set"] == "v6naten"))


def bang() -> list:
    L = ["| dòng | seed | n tệp thật | Req 4 (bị báo) | chỉ 03 (P4) | 03 + kênh khác | chỉ kênh khác | chỉ xoá / chỉ ghép / cả hai | Req 4 khi TẮT 03 |",
         "|---|---|---|---|---|---|---|---|---|"]
    tong = {}
    for nm, d, f in DONG:
        for s in SEEDS:
            R = pickle.load(open(os.path.join(OUT, f"rec_{s}.pkl"), "rb"))
            c, o = nhom(R[(d, True)], f), tat(R[(d, False)], f)
            n = c["n"]
            L.append(f"| {nm} | {s} | {n} | {c['bao']} = {c['bao'] / n:.1%} | {c['chi03']} = {c['chi03'] / n:.1%} | {c['03+khac']} | {c['khac']} | "
                     f"{c['chi_xoa']} / {c['chi_ghep']} / {c['ghep+xoa']} | {o['bao']} = {o['bao'] / o['n']:.1%} |")
            T = tong.setdefault(nm, Counter())
            T.update({k: v for k, v in c.items()}); T["tat"] += o["bao"]; T["ntat"] += o["n"]
        T = tong[nm]
        L.append(f"| **{nm}** | **TB** | {T['n'] / 3:.0f} | {T['bao'] / T['n']:.2%} | {T['chi03'] / T['n']:.2%} | {T['03+khac'] / 3:.1f} | {T['khac'] / 3:.1f} | "
                 f"{T['chi_xoa'] / 3:.1f} / {T['chi_ghep'] / 3:.1f} / {T['ghep+xoa'] / 3:.1f} | {T['tat'] / T['ntat']:.2%} |")
    L += ["", "Kênh khác trong các tệp bị báo (TB 3 seed, dòng vi (b) / en (a)):", ""]
    for nm in ("vi (b)", "en (a)"):
        L.append(f"- {nm}: " + ", ".join(f"{k[2:]} {v / 3:.1f}" for k, v in sorted(tong[nm].items()) if k.startswith("k:")))
    return L


def selftest() -> None:
    r = {"a": {"exp": "01", "excl": False, "final": "03", "rows": [{"t": "xoa"}], "set": "v6natvi", "src": "x"},
         "b": {"exp": "01", "excl": False, "final": "03", "rows": [{"t": "xoa"}, {"t": "02_den"}], "set": "v6natvi", "src": "x"},
         "c": {"exp": "01", "excl": False, "final": "01", "rows": [], "set": "v6natvi", "src": "x"}}
    c = nhom(r, lambda t: True)
    assert (c["n"], c["bao"], c["chi03"], c["03+khac"], c["chi_xoa"]) == (3, 2, 1, 1, 1), c
    print("selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="bang")
    ap.add_argument("--md", default=os.path.join(OUT, "req4.md"))
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    L = bang()
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
