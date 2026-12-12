# 05/12: dong xoa SAI (fp_xoa) nam o dau? khoang cach toi mep thao tac that gan nhat (moi loai) cung tep; tep that -> 'tep that'.
import collections, sys
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K)
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
b = sys.argv[1] if len(sys.argv) > 1 else "gt_p4_ghep_xoa_v1_0412nm"
ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); R = ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))
for s in ("v6natvi", "v6naten"):
    o = collections.Counter(); co_ghep = collections.Counter()
    for r in R:
        if r["set"] != s or r["final"] == "04":
            continue
        ed = [e for e in (r["_m"].get("edits") or []) if RC.is_segment(e)]
        hg = any(RC.row_type(x) == "ghep" for x in r["rows"] or [])
        for x in r["rows"] or []:
            if RC.row_type(x) != "xoa" or not RC.is_segment(x) or RC.contrib({**r, "rows": [x]})["fp_xoa"] == 0:
                continue
            t = (x["start"] + x["end"]) / 2
            if not ed:
                o["tep that / khong thao tac"] += 1; continue
            dd = min((min(abs(t - e["start"]), abs(t - e["end"])), RC.edit_type(e)) for e in ed)
            o[f"{dd[1]} {'<=0,5s' if dd[0] <= 0.5 else '<=2s' if dd[0] <= 2 else '>2s'}"] += 1
            co_ghep["tep co dong ghep" if hg else "tep KHONG co dong ghep"] += 1
    print(s, dict(o), dict(co_ghep))
