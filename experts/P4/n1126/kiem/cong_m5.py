# -*- coding: utf-8 -*-
"""27/11 M5 (lanes/P4/moi_1116/BAO_M5.md): cong DAT TRUOC cho cot xoa TB 5 seed LoRA W6B2 (them seed 3, 4) so voi M3 (ung vien) — muc tieu ON DINH 7b en.
  nat --md M : thuoc cuoi 3 nen + bootstrap tep 7b en (dung s5b.chi) -> cache/n1126_kiem/{QUA|TRUOT}_M5_NAT
  tt  --md M : bo thuc te tt_rows_w6b2m5 vs tt_rows_w6b2m3 -> {QUA|TRUOT}_M5"""
import argparse, json, os, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "b4v"))
import cong as CB  # noqa: E402
CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_kiem"); S3 = CB.S3


def ghi(md, L, qua, ten):
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    for f in (f"QUA_{ten}", f"TRUOT_{ten}"):
        if os.path.exists(os.path.join(CD, f)):
            os.remove(os.path.join(CD, f))
    open(os.path.join(CD, f"{'QUA' if qua else 'TRUOT'}_{ten}"), "w").write("\n".join(L))


def boot7b(bound_fmt, B=500):
    import pickle
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; R = []
    for s in S3:
        b = bound_fmt.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        en = [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]; u = wx.giai_ma("A2X", KCD.Q2)
        try:
            rec = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
        finally:
            u()
        R.append([rec[i] for i in en])
    real = np.array([r["expected"] == "01" for r in R[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]; rng = np.random.default_rng(0); x = np.zeros(B)
    for b in range(B):
        j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]; x[b] = np.mean([RC.metrics([r[k] for k in j])["7b"] for r in R])
    return float(np.mean(x >= 0.65)), float(np.quantile(x, 0.05))


def nat(a):
    U, M = CB.R("p4_w6b2m3"), CB.R("p4_w6b2m5")
    pu, qu = boot7b("gt_p4_w6b2m3_{s}_ns005"); pm, qm = boot7b("gt_p4_w6b2m5_{s}_ns005")
    lo = lambda R: min(R[s]["en"]["7b"] for s in S3)  # noqa: E731
    K = (("vi", "7a"), ("en", "7a"), ("vi", "7b"), ("vi", "10g"), ("en", "10g"), ("vi", "11g"), ("en", "11g"))
    ok = [("1. 7b en: nền thấp nhất ≥ M3 VÀ TB ≥ M3 − 0,005", lo(M) >= lo(U) and CB.m(M, "en", "7b") >= CB.m(U, "en", "7b") - 0.005,
           f"TB {CB.m(U, 'en', '7b'):.4f} → {CB.m(M, 'en', '7b'):.4f}; nền thấp nhất {lo(U):.4f} → {lo(M):.4f}; theo nền " + " / ".join(f"{M[s]['en']['7b']:.3f}" for s in S3)),
          ("2. bootstrap tệp: P(7b en ≥ 0,65) ≥ M3 VÀ phân vị 5 % ≥ M3", pm >= pu and qm >= qu, f"P {pu:.2f} → {pm:.2f}; q05 {qu:.4f} → {qm:.4f}"),
          ("3. 7a / 7b vi / 10g / 11g ≥ −0,005", min(CB.m(M, lg, k) - CB.m(U, lg, k) for lg, k in K) >= -0.005, ", ".join(f"{k} {lg} {CB.m(M, lg, k) - CB.m(U, lg, k):+.4f}" for lg, k in K)),
          ("4. vu oan vi / en ≤ +1", all(CB.vu(M, lg) - CB.vu(U, lg) <= 1 for lg in ("vi", "en")), ", ".join(f"{lg} {CB.vu(U, lg)} → {CB.vu(M, lg)}" for lg in ("vi", "en")))]
    q = all(o for _, o, _ in ok)
    L = ["", "**Cổng natvi M5 (đặt trước, BAO_M5.md): cột xoá TB 5 seed − M3 (ứng viên)**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **M5 natvi: {'QUA' if q else 'TRƯỢT'}**", ""]
    ghi(a.md, L, q, "M5_NAT")


def tt(a):
    R0 = json.load(open(os.path.join(CB.VONG, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(CB.VONG, "tt_rows_w6b2m5.json")))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]
    cell = lambda k, j: (R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None  # noqa: E731
    g = {}
    for j in range(8):
        a0 = a1 = n = 0
        for k in keys:
            c = cell(k, j)
            if c:
                a0 += c[1][0]; a1 += c[0][0]; n += c[1][1]
        g[j] = (a0, a1, n)
    tut = [f"{k.split('|')[0]} {CB.O[j]}: {cell(k, j)[1][0]}/{cell(k, j)[1][1]} → {cell(k, j)[0][0]}/{cell(k, j)[0][1]}" for k in keys for j in range(8)
           if cell(k, j) and "vu oan" not in CB.O[j] and cell(k, j)[0][0] / cell(k, j)[0][1] - cell(k, j)[1][0] / cell(k, j)[1][1] < -0.02 and cell(k, j)[0][0] - cell(k, j)[1][0] < -1]
    ok = [("5. gộp vu oan vi / en tăng ≤ 1 điểm %", all(g[j][2] and (g[j][1] - g[j][0]) / g[j][2] <= 0.01 for j in (3, 7)), f"vi {g[3][0]} → {g[3][1]} / {g[3][2]}; en {g[7][0]} → {g[7][1]} / {g[7][2]}"),
          ("6. gộp xoá en và vi không giảm quá 1 điểm %", all(g[j][2] and (g[j][1] - g[j][0]) / g[j][2] >= -0.01 for j in (2, 6)), f"vi {g[2][0]} → {g[2][1]} / {g[2][2]}; en {g[6][0]} → {g[6][1]} / {g[6][2]}"),
          ("7. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut))]
    q = all(o for _, o, _ in ok) and os.path.exists(os.path.join(CD, "QUA_M5_NAT"))
    L = ["", "**Cổng thực tế M5 (đặt trước): _w6b2m5 − _w6b2m3** (nền vft4v)", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **M5: {'QUA — đề nghị Long nhận' if q else 'TRƯỢT'}**", ""]
    ghi(a.md, L, q, "M5")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "tt"]); ap.add_argument("--md", required=True); a = ap.parse_args()
    {"nat": nat, "tt": tt}[a.cmd](a)
