# 04/12 (P0 tra loi §2.2 / §2.5): Req 4 / 7a / 7b / 10 / 11 (he thong + phan P4) cho cac bien the cat thanh phan, thuoc MOI (bo VSS), nen vft4v.
#  (a)  giai ma chung, thuoc mac dinh ghep_thu (phan vi linear, khong tach xoa)
#  (a') giai ma chung, thuoc cuoi (phan vi higher + tach dong xoa)
#  (b)  giai ma P4 A2X + A1R hoc lai tren chinh bound, thuoc cuoi
import json, os, pickle, sys
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K); sys.path.insert(0, os.path.join(K, "experts/P4/n1126/kiem")); sys.path.insert(0, os.path.join(K, "experts/P4/n1122/a1"))
import on_dinh as OD, s5b
from v6.boundary import fuse9 as F9, fusion as F
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
from experts.P4.n1111.q02_req10_en import wx
BIEN = [("day du", "gt_p4_ghep_xoa_v1_0412nm"), ("- MEPD", "gt_p4catnm1_bo_mep"), ("- MEPD, 1 seed", "gt_p4catnm2_xoa_1seed"),
        ("- MEPD, 1 seed, - bg", "gt_p4catnm3_bo_bg"), ("- MEPD, - bg, - LoRA xoa", "gt_p4catnm4_bo_lora_xoa"), ("chi nen h6i8", "gt_p4catnm5_bo_tr")]
RA = os.path.join(K, "experts/P4/cache/n1204/cat_req.json"); out = json.load(open(RA)) if os.path.exists(RA) else {}


def recs(b, phan_vi, tach, a2x):
    F9.PHAN_VI, F.TACH_XOA = phan_vi, tach; goc = KCD.ZA1_PKL
    try:
        ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); u = None
        if a2x:
            KCD.ZA1_PKL = OD.za1(b); u = wx.giai_ma("A2X", KCD.Q2)
        try:
            R = ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))
        finally:
            u and u()
        return {lg: s5b.chi([r for r in R if r["set"] == ("v6natvi" if lg == "vi" else "v6naten")]) for lg in ("vi", "en")}
    finally:
        KCD.ZA1_PKL = goc; F9.PHAN_VI, F.TACH_XOA = "linear", False


for ten, b in BIEN:
    if ten in out and len(out[ten]) == 3:
        continue
    F9.PHAN_VI, F.TACH_XOA = "linear", False                             # A1R hoc NHU goi (gmh.hoc: mac dinh module, linear / khong tach)
    if not os.path.exists(OD.za1(b)):
        from experts.P4 import giai_ma_hoc as GH
        GH.hoc(b, 0.005)                                                  # A1R tren chinh bound (thuoc cuoi, 0,5 %)
    out[ten] = {"a": recs(b, "linear", False, False), "a2": recs(b, "higher", True, False), "b": recs(b, "higher", True, True)}
    json.dump(out, open(RA + ".tmp", "w"), indent=1); os.replace(RA + ".tmp", RA); print(ten, "xong", flush=True)
for ten, _ in BIEN:
    for k, nm in (("a", "chung, thuoc mac dinh"), ("a2", "chung, thuoc cuoi"), ("b", "A2X+A1R, thuoc cuoi")):
        r = out[ten][k]; print(f"{ten:26s} {nm:22s} " + " | ".join(f"{lg}: 4 {r[lg]['4']:.3f} 7a {r[lg]['7a']:.3f} 7b {r[lg]['7b']:.3f} 10 {r[lg]['10']:.3f} 11 {r[lg]['11']:.3f} 10P4 {r[lg]['10P4']:.3f} 11P4 {r[lg]['11P4']:.3f}" for lg in ("vi", "en")))
