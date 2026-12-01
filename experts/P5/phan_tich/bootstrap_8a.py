# -*- coding: utf-8 -*-
"""P5 · KHOANG TIN CAY bootstrap theo NGUOI cho 8a / 8b / Req6 / Req4 natvi (01/12). Luat doi_ghep nhu mo_phong_8a.
Lay mau lai NGUOI (co hoan lai), CUNG mot bo mau cho moi ban -> khoang tin cay cua CHENH LECH tung cap (ghep doi).
Can cache gt_p5_<tag> cua ghep_thu (cham.sh tao san).
  python experts/P5/phan_tich/bootstrap_8a.py [B=2000] tag1 tag2 ...     (tag = ten trong cham.sh, vd e6sach catkho4_7k)"""
from __future__ import annotations

import collections
import copy
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

KEYS = (("8a", "8a"), ("8a_P", "P"), ("8a_R", "R"), ("8b", "8b"), ("6", "Req6"), ("4", "Req4"))


def doi_ghep(r):
    rows = r.get("rows") or []
    if not any(x.get("level2") == "03_chen_giong_may" and x.get("kind") == "global" for x in rows):
        return r
    r = copy.deepcopy(r)
    r["rows"] = [dict(x, level2="03_chen_giong_may") if RC.row_type(x) == "ghep" and RC.is_segment(x) else x for x in rows]
    return r


def main() -> None:
    a = sys.argv[1:]
    B = int(a[0][2:]) if a and a[0].startswith("B=") else 2000
    tags = [t for t in a if not t.startswith("B=")]
    R = {}
    for t in tags:
        g = "gt_p5_" + t
        ctx = F9.Ctx9(g, g, g, F.NAT_SETS)
        R[t] = {r["id"]: doi_ghep(r) for r in ctx.records(0.005, 0.005, 0.0025, 0.0025) if r["set"] == "v6natvi"}
    ids = sorted(set.intersection(*(set(v) for v in R.values())))
    per = collections.defaultdict(list)
    for i in ids:
        per[R[tags[0]][i]["_m"].get("person") or i].append(i)
    P = sorted(per)
    print(f"natvi {len(ids)} tep, {len(P)} nguoi, B = {B}")
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(P), len(P)) for _ in range(B)]

    def met(t, sel):
        m = RC.metrics([R[t][i] for i in sel])
        return np.array([float(m.get(k, np.nan)) for k, _ in KEYS])

    goc = {t: met(t, ids) for t in tags}
    bs = {t: [] for t in tags}
    for d in draws:
        sel = [i for j in d for i in per[P[j]]]
        for t in tags:
            bs[t].append(met(t, sel))
    bs = {t: np.array(v) for t, v in bs.items()}
    hd = " | ".join(n for _, n in KEYS)
    L = [f"| ban | {hd} |", "|---|" + "---|" * len(KEYS)]
    for t in tags:
        lo, hi = np.nanquantile(bs[t], [.025, .975], axis=0)
        L.append(f"| {t} | " + " | ".join(f"{g:.3f} [{l:.2f}–{h:.2f}]" for g, l, h in zip(goc[t], lo, hi)) + " |")
    for t in tags[1:]:
        d = bs[t] - bs[tags[0]]; lo, hi = np.nanquantile(d, [.025, .975], axis=0)
        pr = np.nanmean(d > 0, axis=0)
        L.append(f"| {t} − {tags[0]} | " + " | ".join(f"{g:+.3f} [{l:+.2f}, {h:+.2f}] p>0={p:.2f}" for g, l, h, p in zip(goc[t] - goc[tags[0]], lo, hi, pr)) + " |")
    out = "\n".join(L)
    print(out)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bootstrap_" + "_".join(tags) + ".md"), "w").write(out + "\n")


if __name__ == "__main__":
    main()
