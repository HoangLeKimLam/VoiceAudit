# -*- coding: utf-8 -*-
"""r5_vuoan tach: records REF (bound gt_p4_q02_zwxx0_<s>_ns005, giai ma A2X nhu q14 REF) @ 0,5 %/kenh, BAT va TAT kenh 03,
dong (b) (nguong khong VSS) va (a) (nguong moi tep that). Ghi out/rec_<s>.pkl: {dong: {id: tom tat tep that / tep sua}}.
  python -m experts.P4.n1112.r5_vuoan.tach --seeds vft4v vft4vs1 vft4vs2
  python -m experts.P4.n1112.r5_vuoan.tach selftest"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
BOUND = "gt_p4_q02_zwxx0_{s}_ns005"


def tom(r: dict, src: str) -> dict:
    """Tom tat mot record: thong tin can cho tach Req 4 (khong giu meta nang)."""
    from v6.natural import req_check as RC
    m = r["_m"]
    return {"set": r["set"], "src": src, "exp": r["expected"], "final": r["final"], "excl": RC.constraint_reasons(r) is not None,
            "dur": m.get("duration") or m.get("dur"), "person": r["_g"], "kind": r["kind"],
            "rows": [{k: x.get(k) for k in ("level2", "via", "kind", "start", "end", "joint", "p", "nm")} | {"t": RC.row_type(x)} for x in r["rows"]]}


def chay(s: str) -> dict:
    from experts.P4.n1111.q02_req10_en import wx
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    b = BOUND.format(s=s); out = {}
    for dong, drop in (("b", ("vss",)), ("a", ())):
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=drop)
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        fold = dict(ctx.fold)
        u = wx.giai_ma("A2X")
        try:
            for bat in (True, False):
                ctx._r3.clear()
                if not bat:
                    ctx.rows03 = lambda q, _c=ctx: {i: [] for i in _c.ids}       # tat han kenh 03 (ghep + xoa)
                R = ctx.records(0.005, 0.005, 0.0025, 0.0)
                out[(dong, bat)] = {r["id"]: tom(r, src[r["id"]]) | {"fold": fold.get(r["id"])} for r in R}
                print(f"{s} ({dong}) 03 {'BAT' if bat else 'TAT'}: {len(R)} records", flush=True)
        finally:
            u()
        del ctx; gc.collect()
    return out


def selftest() -> None:
    r = {"_m": {"duration": 3.0}, "_g": "p", "set": "v6natvi", "expected": "01", "final": "01", "kind": "goc", "rows": []}
    t = tom(r, "x")
    assert t["dur"] == 3.0 and t["rows"] == [] and t["src"] == "x"
    print("selftest OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay")
    ap.add_argument("--seeds", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    os.makedirs(OUT, exist_ok=True)
    for s in a.seeds:
        p = os.path.join(OUT, f"rec_{s}.pkl")
        if not os.path.exists(p):
            pickle.dump(chay(s), open(p, "wb"))
            print("->", p, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
    main()
