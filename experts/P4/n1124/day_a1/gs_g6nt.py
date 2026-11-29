# -*- coding: utf-8 -*-
"""24/11 (CONTEXT #408) — GIA DINH (khong phai so chinh thuc): thuoc cuoi cua cot cham day DM3 neu loai mot so tep THAT (ban sao logic n1122/a1/gs.py, doi bound + kich ban).
  RO  = 6 tep thay ro vet tren pho (22/11, chon tu cot UNG VIEN)
  D4  = 4 tep vi thay ro vet trong top-7 cua cot DAY (24/11, experts/P4/dem/a1_pho_day) + 1 en (0125)
  D7  = top-7 vi + top-4 en cua cot DAY (tran tren)
  python gs_dm.py --md experts/P4/dem/N1124_DM3_GIA_DINH.md"""
import argparse, json, os, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1122", "a1"))
import gs  # noqa: E402
D4 = ["v6nat_nguyen_ban_0412", "v6nat_nguyen_ban_0064", "v6nat_nen_cuc_bo_ky_0006", "v6nat_nguyen_ban_0247", "v6naten_nguyen_ban_0125"]
D7 = D4 + ["v6nat_nguyen_ban_vsasv_0017", "v6nat_nguyen_ban_vsasv_0076", "v6nat_nguyen_ban_vsasv_0105", "v6naten_nguyen_ban_0538", "v6naten_nguyen_ban_0423", "v6naten_nguyen_ban_0549"]
KB = {"goc": [], "RO": gs.RO, "T5": gs.T5, "T5D": list(dict.fromkeys(gs.T5 + D7))}; K = gs.K

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True); ap.add_argument("--bound", default="gt_p4_dm3_{s}_ns005"); a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    F9.PHAN_VI, F.TACH_XOA = "higher", True; R = {}
    for s in gs.SEEDS:
        b = a.bound.format(s=s)
        for nm, bo in KB.items():
            ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",)); bo_ = set(bo); assert bo_ <= set(ctx.ids), bo_ - set(ctx.ids)
            ctx.real = [i for i in ctx.real if i not in bo_]; ctx.ids = [i for i in ctx.ids if i not in bo_]
            src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
            sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
            u = wx.giai_ma("A2X")
            try:
                rec = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
            finally:
                u()
            for lg in sets:
                c = KCD._chi([rec[i] for i in sets[lg]]); R[(nm, s, lg)] = {k: float(c[k]) for k in K} | {"nt": c["nt"], "vg": c["vg"], "v03": c["v03"]}
            print(s, nm, {lg: round(R[(nm, s, lg)]["7b"], 4) for lg in sets}, flush=True); del ctx
    L = [f"# N1124 — GIẢ ĐỊNH (KHÔNG phải số chính thức): thước cuối của bound `{a.bound}` nếu loại một số tệp THẬT", "",
         "TB 3 nền. RO = 6 tệp thấy rõ vết (22/11); D4 = 4 tệp vi thấy rõ trong top-7 cột chấm dày + 1 en; D7 = top-7 vi + top-4 en của cột chấm dày (trần). Chỉ P0 quyết được việc loại.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| kịch bản | tệp thật | " + " | ".join(K) + " | vg / v03 (tổng 3 nền) |", "|---|---|" + "---|" * (len(K) + 1)]
        for nm in KB:
            m = [R[(nm, s, lg)] for s in gs.SEEDS]
            L.append(f"| {nm} | {m[0]['nt']} | " + " | ".join((f"{100 * np.mean([x[k] for x in m]):.2f} %" if k == "4" else f"{np.mean([x[k] for x in m]):.4f}") for k in K) + f" | {sum(x['vg'] for x in m)} / {sum(x['v03'] for x in m)} |")
        L.append("")
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    json.dump({f"{a_}|{b_}|{c_}": v for (a_, b_, c_), v in R.items()}, open(os.path.join(KHO, "experts", "P4", "cache", "n1124_day_a1", "g6nt_gia_dinh.json"), "w"))
