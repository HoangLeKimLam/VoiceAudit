# 05/12: tach Req 10 theo loai thao tac that: dat / bo sot (khong dong cung loai trung) / co dong trung nhung mep lech > 500 ms.
# Hai giai ma: chung (thuoc mac dinh ghep_thu) va P4 (A2X + A1R, thuoc cuoi) nhu cat_req.py. Ban goi p4_ghep_xoa_v1, nhan 01/12.
import collections, os, sys
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K); sys.path.insert(0, os.path.join(K, "experts/P4/n1126/kiem"))
import on_dinh as OD
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from experts.P4.n1111.q02_req10_en import wx
b = "gt_p4_ghep_xoa_v1_0412nm"


def recs(phan_vi, tach, a2x):
    F9.PHAN_VI, F.TACH_XOA = phan_vi, tach; goc = KCD.ZA1_PKL; u = None
    try:
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS)
        if a2x:
            KCD.ZA1_PKL = OD.za1(b); u = wx.giai_ma("A2X", KCD.Q2)
        return ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))
    finally:
        u and u(); KCD.ZA1_PKL = goc; F9.PHAN_VI, F.TACH_XOA = "linear", False


for ten, R in (("chung, thuoc mac dinh", recs("linear", False, False)), ("A2X + A1R, thuoc cuoi", recs("higher", True, True))):
    for s in ("v6natvi", "v6naten"):
        c = collections.defaultdict(collections.Counter)
        for r in R:
            if r["set"] != s or r["final"] == "04":
                continue
            rows = r["rows"] or []
            for e in r["_m"].get("edits") or []:
                if not RC.is_segment(e):
                    continue
                t = RC.edit_type(e); same = [x for x in rows if RC.row_type(x) == t and RC.is_segment(x)]
                if any(RC.edge_ok(e, x, t) for x in same):
                    k = "dat"
                elif any(RC.seg_match(e, x, t) for x in same):
                    st = min((x for x in same if RC.seg_match(e, x, t)), key=lambda x: max(abs(x["start"] - e["start"]), abs(x["end"] - e["end"])))
                    k = "lech_dau" if abs(st["start"] - e["start"]) > 0.5 and abs(st["end"] - e["end"]) <= 0.5 else "lech_cuoi" if abs(st["end"] - e["end"]) > 0.5 and abs(st["start"] - e["start"]) <= 0.5 else "lech_2"
                else:
                    k = "bo_sot"
                c[t][k] += 1; c["TONG"][k] += 1; c["TONG_P4" if t in ("ghep", "xoa") else "TONG_khac"][k] += 1
        print(f"== {ten} {s}")
        for t, v in sorted(c.items(), key=lambda x: -sum(x[1].values())):
            n = sum(v.values()); print(f"  {t:22s} n {n:4d} dat {v['dat']/n:.3f} | bo_sot {v['bo_sot']:4d} lech_dau {v['lech_dau']:3d} lech_cuoi {v['lech_cuoi']:3d} lech_2 {v['lech_2']:3d}")
