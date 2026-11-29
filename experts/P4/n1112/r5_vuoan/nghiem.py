# -*- coding: utf-8 -*-
"""r5_vuoan nghiem (buoc 0, CPU, chi doc OOF): gia cua viec P4 chay kenh 03 CHAT hon ngan sach de keo Req 4 en <= 3 %.
Tren REF (bound gt_p4_q02_zwxx0_<s>_ns005, giai ma A2X nhu q14), dong vi (b) / en (a):
  f03 in {0,5 %, 0,4 %, 0,3 %, 0,25 %} (phan vi tuyen tinh nhu hien tai)  +  'cao' = 0,5 % voi np.quantile(method='higher') CHI cho khoa
  nguong kenh 03 (b0 / b1 / cap*) — dung cau hoi A4 (1211_P4_cau-hoi-P0.md). Kenh P3 / dau giu nguyen.
  -> out/nghiem_<s>.json {arm: {lg: chi so KCD._chi + req4}}
  python -m experts.P4.n1112.r5_vuoan.nghiem --seeds vft4v vft4vs1 vft4vs2   ·   selftest"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
BOUND = "gt_p4_q02_zwxx0_{s}_ns005"
ARMS = (("f0.5", 0.005, False), ("f0.4", 0.004, False), ("f0.3", 0.003, False), ("f0.25", 0.0025, False), ("cao0.5", 0.005, True))


def la_03(key: str) -> bool:
    return key in ("b0", "b1") or key.startswith("cap")


def th_cao(orig):
    """Ctx9.th voi method='higher' cho khoa kenh 03 (so tep vuot <= q*n tren fold khac)."""
    def th(self, key, vals, q):
        if not la_03(key):
            return orig(self, key, vals, q)
        k = (key, q, "cao")
        if k not in self._th:
            out = {}
            for lg in set(self.lang[i] for i in self.real):
                for f in range(5):
                    v = [vals[i] for i in self.real if self.fold[i] != f and self.lang[i] == lg]
                    out[(lg, f)] = float(np.quantile(v, 1 - q, method="higher"))
            self._th[k] = out
        return self._th[k]
    return th


def chay(s: str) -> dict:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    b = BOUND.format(s=s)
    ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    res, orig = {}, F9.Ctx9.th
    for nm, f, cao in ARMS:
        ctx._r3.clear()
        if cao:
            F9.Ctx9.th = th_cao(orig)
        u = wx.giai_ma("A2X")
        try:
            R = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
        finally:
            u(); F9.Ctx9.th = orig
        res[nm] = {}
        for lg, ids in sets.items():
            c = KCD._chi([R[i] for i in ids]); c.pop("per", None)
            res[nm][lg] = {k: float(v) for k, v in c.items()}
        print(f"{s} {nm}: " + " | ".join(f"{lg} 7a {res[nm][lg]['7a']:.3f} 7b {res[nm][lg]['7b']:.3f} R4 {res[nm][lg]['4']:.4f} v03 {res[nm][lg]['v03']:.0f} "
                                         f"R10g {res[nm][lg]['10g']:.3f}" for lg in sets), flush=True)
    del ctx; gc.collect()
    return res


def selftest() -> None:
    assert la_03("b0") and la_03("capx") and not la_03("r0") and not la_03("h1")
    v = np.arange(456.0)
    assert (v >= np.quantile(v, 0.995, method="higher")).sum() <= int(0.005 * 456) + 1
    print("selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay")
    ap.add_argument("--seeds", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    for s in a.seeds:
        p = os.path.join(OUT, f"nghiem_{s}.json")
        if not os.path.exists(p):
            json.dump(chay(s), open(p, "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
    main()
