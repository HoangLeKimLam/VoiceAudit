# -*- coding: utf-8 -*-
"""A1 — GIA DINH (khong phai so chinh thuc): thuoc cuoi cua ung vien W6B2M3 neu loai mot so tep THAT dat nguong (nhu da loai VSS).
  RO = tep co vet gian doan THAY RO tren pho (Claude xem anh pho 22/11, experts/P4/dem/N1122_A1_PHO.md): 5 vi + 1 en
  T5 = top-5 moi cot moi ngon ngu (N1120_TEP_THAT_DAU.md) — tran tren cua A1
  python experts/P4/n1122/a1/gs.py --md experts/P4/dem/N1122_A1_GIA_DINH.md"""
import argparse, json, os, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); K = ("7a", "7b", "10g", "10x", "11g", "4")
RO = ["v6nat_nguyen_ban_0126", "v6nat_nguyen_ban_0412", "v6nat_nguyen_ban_vsasv_0045", "v6nat_nguyen_ban_0114", "v6nat_nguyen_ban_0064", "v6naten_nguyen_ban_0268"]
T5 = RO + ["v6nat_nen_cuc_bo_ky_0021", "v6nat_nguyen_ban_0339", "v6nat_nen_cuc_bo_ky_0097", "v6nat_nguyen_ban_0229", "v6nat_nguyen_ban_0141",
           "v6naten_nguyen_ban_0538", "v6naten_nguyen_ban_0423", "v6naten_nguyen_ban_0371", "v6naten_nguyen_ban_0549",
           "v6naten_nguyen_ban_0125", "v6naten_nguyen_ban_0292", "v6naten_nguyen_ban_0114", "v6naten_nen_toan_cuc_0223"]
KB = {"goc": [], "RO (6 tệp thấy rõ vết)": RO, "T5 (top-5 mỗi cột)": T5}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True); a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    R = {}
    for s in SEEDS:
        b = f"gt_p4_w6b2m3_{s}_ns005"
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
    CT = {"7a": 0.80, "7b": 0.65, "10g": 0.78, "10x": 0.78, "11g": 0.80, "4": 0.03}
    L = ["# N1122 — A1 GIẢ ĐỊNH: thước cuối của ứng viên nếu loại các tệp THẬT đặt ngưỡng (KHÔNG phải số chính thức)", "",
         "Ứng viên FBGME3_W6B2M3, thước cuối (A2X, «higher», tách dòng xoá, 0,5 %/kênh), TB 3 nền. Tệp bị loại ra khỏi cả tập đặt ngưỡng lẫn tập chấm (như VSS). "
         "Chỉ P0 mới quyết được việc loại; bảng này cho biết đang đặt cược bao nhiêu vào việc Long nghe (A1).", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| kịch bản | tệp thật | " + " | ".join(f"{k} ({'≤' if k == '4' else '≥'} {CT[k]:g})" for k in K) + " | vg / v03 (tổng 3 nền) |", "|---|---|" + "---|" * (len(K) + 1)]
        for nm in KB:
            m = [R[(nm, s, lg)] for s in SEEDS]; c = []
            for k in K:
                v = np.mean([x[k] for x in m]); ok = v <= CT[k] if k == "4" else v >= CT[k]
                c.append((f"{100 * v:.2f} %" if k == "4" else f"{v:.4f}") + (" ✅" if ok else ""))
            L.append(f"| {nm} | {m[0]['nt']} | " + " | ".join(c) + f" | {sum(x['vg'] for x in m)} / {sum(x['v03'] for x in m)} |")
        L.append("")
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    json.dump({f"{a_}|{b_}|{c_}": v for (a_, b_, c_), v in R.items()}, open(os.path.join(KHO, "experts", "P4", "cache", "n1122_bs", "a1_gia_dinh.json"), "w"))
