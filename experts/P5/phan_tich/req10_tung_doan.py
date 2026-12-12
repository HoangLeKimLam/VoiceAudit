# -*- coding: utf-8 -*-
"""P5 · 08/12: Req 10 tung doan may natvi - dong may (start, end, via) cua tung ban cham, OK / SAI theo moc <= 500 ms. Chay tu goc kho:
  .venv/bin/python experts/P5/phan_tich/req10_tung_doan.py gt_p5_<ten>_t4 [...]"""
import copy
import sys

sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402


def doi_ghep(r):
    r = copy.deepcopy(r); rows = r.get("rows") or []
    if any(x.get("level2") == "03_chen_giong_may" and x.get("kind") == "global" for x in rows):
        r["rows"] = [dict(x, level2="03_chen_giong_may", via=str(x.get("via")) + "+doi") if RC.row_type(x) == "ghep" and RC.is_segment(x) else x for x in rows]
    return r


out = {}
for tag in sys.argv[1:]:
    ctx = F9.Ctx9(tag, tag, tag, F.NAT_SETS)
    for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0025)):
        if r["set"] != "v6natvi":
            continue
        r = doi_ghep(r)
        if RC.constraint_reasons(r) is not None:
            continue
        eds = [e for e in ((r.get("_m") or {}).get("edits") or []) if RC.edit_type(e) == "may" and RC.is_segment(e)]
        if not eds or any(RC.edit_type(e) == "may" and not RC.is_segment(e) for e in ((r.get("_m") or {}).get("edits") or [])):
            continue
        rows = [x for x in RC.live_rows(r) if RC.row_type(x) == "may" and RC.is_segment(x)]
        allrows = list(r.get("rows") or [])
        for e in eds:
            ok = any(RC.edge_ok(e, x, "may") for x in rows)
            out.setdefault((r["id"][-22:], round(e["start"], 2), round(e["end"], 2)), {})[tag] = (
                ok, [(round(x["start"], 2), round(x["end"], 2), str(x.get("via"))[:14]) for x in rows],
                [(str(x.get("level2"))[:9], x.get("kind")[:3], round(x.get("start") or 0, 2), round(x.get("end") or 0, 2), str(x.get("via"))[:10])
                 for x in allrows if not (RC.row_type(x) == "may" and RC.is_segment(x))])
tags = sys.argv[1:]
for k in sorted(out):
    print(k[0], f"that {k[1]}-{k[2]} ({k[2] - k[1]:.2f}s)")
    for t in tags:
        ok, rows, khac = out[k].get(t, (None, [], []))
        print(f"    {t[-10:]:>10s} {'OK ' if ok else 'SAI'} may: {rows}  · khac: {khac[:4]}")
