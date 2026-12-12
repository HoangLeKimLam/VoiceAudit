# 05/12: tach 7b (F1 xoa) thanh TP / FP / FN theo nhom tep, ban goi p4_ghep_xoa_v1 nhan 01/12, thuoc mac dinh ghep_thu (linear, khong tach).
import collections, os, sys
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K)
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
b = sys.argv[1] if len(sys.argv) > 1 else "gt_p4_ghep_xoa_v1_0412nm"
ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); R = ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))
for lg, s in (("vi", "v6natvi"), ("en", "v6naten")):
    g = collections.defaultdict(lambda: collections.Counter())
    for r in R:
        if r["set"] != s:
            continue
        if r["final"] == "04":
            continue                                    # tep Constraint chuyen 04: metrics loai (n_excl)
        c = RC.contrib(r); n = c["nr_xoa"]; fp = c["fp_xoa"]
        if not n and not fp:
            continue
        nhom = r["kind"] + ("" if r["cfg"] == "goc" else "@" + r["cfg"])
        for k in ("nr_xoa", "tp_xoa", "fp_xoa", "hr_xoa"):
            g[nhom][k] += c[k]; g["TONG"][k] += c[k]
        g[nhom]["tep"] += 1; g["TONG"]["tep"] += 1
    print(f"== {lg}")
    for k, v in sorted(g.items(), key=lambda x: -x[1]["nr_xoa"]):
        tp, fp, nr, hr = v["tp_xoa"], v["fp_xoa"], v["nr_xoa"], v["hr_xoa"]
        print(f"{k:22s} tep {v['tep']:5.0f} moi_that {nr:5.0f} trung {hr:5.0f} (R {hr/max(nr,1):.2f}) dong_dung {tp:5.0f} dong_sai {fp:5.0f}")
    t = g["TONG"]; P = t["tp_xoa"] / max(t["tp_xoa"] + t["fp_xoa"], 1); Rr = t["hr_xoa"] / max(t["nr_xoa"], 1)
    print(f"P {P:.3f} R {Rr:.3f} F1 {2*P*Rr/max(P+Rr,1e-9):.3f}")
