# 05/12: dong xoa nam sat mep dong ghep cung tep (|t_xoa - mep ghep| <= d) - bao nhieu la dung / sai? (do tren records thuoc mac dinh)
import sys
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K)
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
b = sys.argv[1] if len(sys.argv) > 1 else "gt_p4_ghep_xoa_v1_0412nm"
ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); R = ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))
for s in ("v6natvi", "v6naten"):
    for d in (0.3, 0.6, 1.0):
        dung = sai = 0
        for r in R:
            if r["set"] != s or r["final"] == "04":
                continue
            rows = r["rows"] or []; edits = RC.edits_of(r) if hasattr(RC, "edits_of") else None
            gh = [x for x in rows if RC.row_type(x) == "ghep" and RC.is_segment(x)]
            for x in rows:
                if RC.row_type(x) != "xoa" or not RC.is_segment(x):
                    continue
                t = (x["start"] + x["end"]) / 2
                if any(min(abs(t - g["start"]), abs(t - g["end"])) <= d or g["start"] <= t <= g["end"] for g in gh):
                    c = RC.contrib({**r, "rows": [x]})
                    dung += c["tp_xoa"]; sai += c["fp_xoa"]
        print(s, f"d {d}: dong xoa sat ghep: dung {dung:.0f} sai {sai:.0f}")
