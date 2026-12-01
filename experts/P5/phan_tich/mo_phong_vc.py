# -*- coding: utf-8 -*-
"""P5 · mo phong luat 'doi giong AI uu tien' (01/12): tep co CA dau 02_giong_toan_cuc (toan tep) LAN dau 03_chen_giong_may (toan tep)
-> bo dong giong may toan tep (doi giong AI = 02 cua P3, khong goi la may). Cong them luat doi_ghep (DE_XUAT 24/11). In 8a / 8b / Req4 / % dung kieu.
  .venv/bin/python experts/P5/phan_tich/mo_phong_vc.py gt_p5_<tag>"""
import collections, copy, sys
sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
tag = sys.argv[1]
ctx = F9.Ctx9(tag, tag, tag, F.NAT_SETS)
recs = ctx.records(0.005, 0.005, 0.0025, 0.0025)
G = lambda x, l: x.get("level2") == l and x.get("kind") == "global"


def final_of(r, rows):
    return "04" if r["final"] == "04" else "03" if any(x["level2"].startswith("03") for x in rows) else "02" if rows else "01"


def conv(r, vc, doi):
    r = copy.deepcopy(r); rows = list(r.get("rows") or [])
    if vc and any(G(x, "02_giong_toan_cuc") for x in rows):
        rows = [x for x in rows if not G(x, "03_chen_giong_may")]
    if doi and any(G(x, "03_chen_giong_may") for x in rows):
        rows = [dict(x, level2="03_chen_giong_may") if RC.row_type(x) == "ghep" and RC.is_segment(x) else x for x in rows]
    r["rows"] = rows; r["final"] = final_of(r, rows); r["correct"] = r["final"] == r["expected"]; return r


for vc, doi in ((False, False), (True, False), (False, True), (True, True)):
    by = collections.defaultdict(list)
    for r in recs: by[r["set"]].append(conv(r, vc, doi))
    for s in ("v6natvi", "v6naten"):
        m = RC.metrics(by[s]); g = lambda k: round(float(m.get(k, float("nan"))), 3)
        kk = collections.defaultdict(lambda: [0, 0])
        for r in by[s]:
            if r["final"] != "04": kk[r["kind"]][0] += r["correct"]; kk[r["kind"]][1] += 1
        kd = " ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in sorted(kk.items()) if k in ("doi_giong_ai", "may_ca_file", "giong_toan_cuc", "giong_cuc_bo_ky"))
        print(f"vc={int(vc)} doi_ghep={int(doi)} {s} 8a {g('8a')} (P {g('8a_P')} R {g('8a_R')}) 8b {g('8b')} Req4 {g('4')} Req6 {g('6')} Req1 {g('1')} | {kd}")
