# -*- coding: utf-8 -*-
"""P5 · Req 10 / 11 RIENG phan giong may (02/12): req_check tinh chung moi loai sua; o day chi dem thao tac 03_chen_giong_may MOT DOAN.
Req 10 = ti le doan may that co dong may hai mep lech <= 500 ms; Req 11 = IoU trung binh (tren doan bat duoc; '11m' tinh ca doan sot = 0).
Theo luat doi_ghep (DE_XUAT 24/11) nhu mo_phong_8a.py. Can cache gt_<tag> cua ghep_thu.
  .venv/bin/python experts/P5/phan_tich/req10_11_may.py gt_p5_<tag> [gt_p5_<tag2> ...]"""
import collections
import copy
import sys

sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402


def doi_ghep(r: dict) -> dict:
    r = copy.deepcopy(r); rows = r.get("rows") or []
    if any(x.get("level2") == "03_chen_giong_may" and x.get("kind") == "global" for x in rows):
        r["rows"] = [dict(x, level2="03_chen_giong_may") if RC.row_type(x) == "ghep" and RC.is_segment(x) else x for x in rows]
    return r


def dem(recs: list) -> dict:
    """Dem Req 10 / 11 cho thao tac giong may mot doan (ham thuan tren ban ghi da giai ma)."""
    c = collections.Counter()
    for r in recs:
        if RC.constraint_reasons(r) is not None:
            continue
        eds = [e for e in ((r.get("_m") or {}).get("edits") or []) if RC.edit_type(e) == "may" and RC.is_segment(e)]
        if not eds or any(RC.edit_type(e) == "may" and not RC.is_segment(e) for e in ((r.get("_m") or {}).get("edits") or [])):
            continue
        rows = [x for x in RC.live_rows(r) if RC.row_type(x) == "may" and RC.is_segment(x)]
        for e in eds:
            c["n"] += 1
            c["k10"] += any(RC.edge_ok(e, x, "may") for x in rows)
            ov = [v for v in (RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in rows) if v > 0]
            if ov:
                c["n11"] += 1; c["s11"] += max(ov)
    return c


for tag in sys.argv[1:]:
    ctx = F9.Ctx9(tag, tag, tag, F.NAT_SETS)
    by = collections.defaultdict(list)
    for r in (ctx.cham if hasattr(ctx, "cham") else (lambda x: x))(ctx.records(0.005, 0.005, 0.0025, 0.0025)):   # 05/12: bo VSS (quyet dinh 22)
        by[r["set"]].append(doi_ghep(r))
    for s in ("v6natvi", "v6naten"):
        c = dem(by[s])
        if c["n"]:
            print(f"{tag} {s} doan may {c['n']} · Req10 moc<=500ms {c['k10'] / c['n']:.3f} · Req11 IoU (doan bat duoc {c['n11']}) "
                  f"{c['s11'] / max(1, c['n11']):.3f} · IoU tinh ca doan sot {c['s11'] / c['n']:.3f}")
