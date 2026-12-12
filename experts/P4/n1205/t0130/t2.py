import os, sys, collections
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); os.chdir(KHO)
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
from experts.P4.n1111.q02_req10_en import wx
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = ()
B = "gt_p4_w6b2m3_vft4v_ns005"
KCD.ZA1_PKL = os.path.join(KHO, "experts/P4/cache/giai_ma_hoc_w6b2m3_vft4v_ns005.pkl")
ctx = F9.Ctx9(B, B, "h2", F.NAT_SETS, drop_real_src=("vss",))
u = wx.giai_ma("A2X")
try:
    R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    th = dict(ctx._th)
finally:
    u()
cap = th[("capBx", 0.001)]
print("nguong cap theo (ngon ngu, fold):", {k: round(v, 4) for k, v in sorted(cap.items())})
print("nguong b0 0,5% / 0,4%:", {k: (round(th[("b0", 0.005)][k], 4), round(th[("b0", 0.004)][k], 4)) for k in sorted(cap)})
C = collections.Counter()
for i, r in R.items():
    if i in ctx.drop: continue
    lg = ctx.lang[i]; that = i in ctx.real
    if lg == "vi" and str(ctx.items[i]["meta"].get("source")) == "vss": continue
    caps = [x for x in r["rows"] if x.get("cap")]
    if not caps: continue
    C[(lg, "that" if that else "sua", "tep co dong cap")] += 1
    if that:
        C[(lg, "that", "final 03 chi nho cap")] += int(all(x.get("cap") for x in r["rows"] if x.get("level2") == "03_ghep_giong_that"))
        continue
    eds = [e for e in (r["_m"].get("edits") or []) if RC.is_segment(e) and RC.edit_type(e) == "ghep"]
    C[(lg, "sua", "dong cap trung moc ghep")] += sum(any(RC.seg_match(e, x, "ghep") for e in eds) for x in caps)
    C[(lg, "sua", "dong cap")] += len(caps)
    C[(lg, "sua", "tep chi co dong cap (ghep)")] += int(all(x.get("cap") for x in r["rows"] if x.get("level2") == "03_ghep_giong_that"))
for k in sorted(C): print(k, C[k])
nr = collections.Counter(ctx.lang[i] for i in ctx.real if i not in ctx.drop and not (ctx.lang[i] == "vi" and str(ctx.items[i]["meta"].get("source")) == "vss"))
print("tep that:", dict(nr))
