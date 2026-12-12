import os, sys, pickle, json
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); os.chdir(KHO)
from v6.boundary import fuse9 as F9, fusion as F
from experts.P4.n1111.q02_req10_en import wx
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = ()
B = "gt_p4_w6b2m3_vft4v_ns005"
KCD.ZA1_PKL = os.path.join(KHO, "experts/P4/cache/giai_ma_hoc_w6b2m3_vft4v_ns005.pkl")
ctx = F9.Ctx9(B, B, "h2", F.NAT_SETS, drop_real_src=("vss",))
IDS = ["v6naten_nguyen_ban_0130", "v6nat_nguyen_ban_0353", "v6nat_nguyen_ban_0141"]
def run(tag, u=None):
    ctx._r3.clear()
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        if u: u()
    return R
out = {}
R0 = run("chung")
# A1 only (no cap channel) to isolate step
u1 = KCD.patch_a1(); R1 = run("A1R", u1)
R2 = run("A2X", wx.giai_ma("A2X"))
def n03(R, lg):
    ids = [i for i in ctx.real if ctx.lang[i] == lg and i in R and i not in ctx.drop]
    return sorted(i for i in ids if str(R[i]["final"]) == "03")
for lg in ("vi", "en"):
    a, b, c = n03(R0, lg), n03(R1, lg), n03(R2, lg)
    print(lg, "real 03: chung", len(a), "A1R", len(b), "A2X+A1R", len(c), "| them", sorted(set(c) - set(a)), "bot", sorted(set(a) - set(c)), "| A1R vs chung them", sorted(set(b)-set(a)), "bot", sorted(set(a)-set(b)))
for i in IDS:
    print("=====", i, "lang", ctx.lang[i], "fold", ctx.fold[i], "dur", round(len(ctx.PB[i]) * 0.02, 2), "s")
    for nm, R in (("chung", R0), ("A1R", R1), ("A2X", R2)):
        r = R[i]
        rows = [x for x in (r.get("rows") or r.get("_rows") or []) ]
        print(" ", nm, "final", r["final"], "keys", [k for k in r.keys()][:20])
        for x in r.get("rows", []) if isinstance(r.get("rows"), list) else []:
            print("    ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k in ("level2", "start", "end", "p", "margin", "nm", "via", "cap")})
pickle.dump({"R0": {i: R0[i] for i in IDS}, "R1": {i: R1[i] for i in IDS}, "R2": {i: R2[i] for i in IDS}}, open(os.path.join(os.path.dirname(__file__), "rec.pkl"), "wb"))
# thresholds and channel scores
th = {k: v for k, v in ctx._th.items()}
for i in IDS:
    lg, f = ctx.lang[i], ctx.fold[i]
    print(i, "mb", np.round(ctx.mb[i], 4), {str(k): round(v[(lg, f)], 4) for k, v in th.items() if (lg, f) in v})
    print("  cap_x", wx.cap_x(ctx.PB[i], lg), "cap_B(col0)", KCD.diem_cap(ctx.PB[i]))
