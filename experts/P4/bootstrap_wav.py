# -*- coding: utf-8 -*-
"""P4 - khoang tin cay 95 % cho Delta(arm - fuse1) cua 7a / 7b / FA03 tren tap co wav: bootstrap THEO NGUOI NOI (ghep cap: cung mau cho ca hai),
nguong giu co dinh nhu danh_gia_wav (tu tep that co wav). Bao ti le lan Delta > 0.
  python -m experts.P4.bootstrap_wav combo_v_vbal [--n 1000]   -> experts/P4/dem/BOOT_<arm>.md"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

from experts.P4 import common as C


def recs_of(arm, items, base, wav, drop=()):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.product import ghep_thu as GT
    tag = "fuse1"
    if arm != "fuse1":
        m, _ = GT.merge_frames(base, [("ghep", 0, os.path.join(C.OOF_DIR, f"{arm}.pkl"), 0), ("xoa", 1, os.path.join(C.OOF_DIR, f"{arm}.pkl"), 1)], "replace")
        tag = "gt_p4b_" + arm
        pickle.dump(m, open(C.D.tagged(C.D.OOFP, tag), "wb"))
    try:
        ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=drop)
        ctx.real = [i for i in ctx.real if i in wav]
        ids = [i for i in ctx.ids if i in wav and str(ctx.items[i]["meta"].get("source")) not in drop]
        return {r["id"]: r for r in ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"], ids=ids)}
    finally:
        if arm != "fuse1":
            os.remove(C.D.tagged(C.D.OOFP, tag))


def stat(rs):
    from v6.natural import req_check as RC
    m = RC.metrics(rs)
    re_ = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
    fa = sum(any(x["level2"] == "03_ghep_giong_that" for x in r["rows"]) for r in re_) / max(len(re_), 1)
    return np.array([m.get("7a", np.nan), m.get("7b", np.nan), fa])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--n", type=int, default=1000); a = ap.parse_args()
    items, base = C.items_nat(), C.fuse1()
    wav = {i for i in base if i in items and items[i]["set"] in C.NAT and items[i]["cfg"] == "goc" and items[i]["wav"]}
    L = [f"# Bootstrap theo nguoi noi: {a.arm} - fuse1 (tap co wav, nguong co dinh, {a.n} lan)", "",
         "| bo | VSS | chi so | fuse1 | arm | Delta | CI 95 % | P(Delta > 0) |", "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for lab, drop in (("co", ()), ("bo", ("vss",))):
        R0, R1 = recs_of("fuse1", items, base, wav, drop), recs_of(a.arm, items, base, wav, drop)
        for s in ("v6natvi", "v6naten"):
            if drop and s == "v6naten":
                continue
            grp = defaultdict(list)
            for i, r in R0.items():
                if r["set"] == s:
                    grp[str(items[i]["meta"].get("person"))].append(i)
            keys = list(grp)
            full0, full1 = stat([R0[i] for k in keys for i in grp[k]]), stat([R1[i] for k in keys for i in grp[k]])
            D = []
            for _ in range(a.n):
                ks = rng.choice(len(keys), len(keys))
                ids = [i for k in ks for i in grp[keys[k]]]
                D.append(stat([R1[i] for i in ids]) - stat([R0[i] for i in ids]))
            D = np.array(D)
            for c, name in enumerate(("7a", "7b", "FA03")):
                lo, hi = np.nanpercentile(D[:, c], [2.5, 97.5])
                L.append(f"| {s} | {lab} | {name} | {full0[c]:.3f} | {full1[c]:.3f} | {full1[c] - full0[c]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {np.nanmean(D[:, c] > 0):.2f} |")
            print("\n".join(L[-3:]), flush=True)
    p = os.path.join(C.DEM, f"BOOT_{a.arm}.md"); open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("->", p)


if __name__ == "__main__":
    main()
