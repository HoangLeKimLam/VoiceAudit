# -*- coding: utf-8 -*-
"""HM (lanes/P4/moi_1116/BAO_LS.md, khai 24/11): hap thu dong XOA nam tren doan GHEP da bao. Boc rows03 cua A2X (khong sua ma goc).
  python hm.py --md experts/P4/dem/N1124_HM_TC.md        selftest: python hm.py --selftest"""
import argparse, json, os, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); K = ("7a", "7b", "10g", "10x", "11g", "4"); LE = 0.3
ARMS = {"UV": "gt_p4_w6b2m3_{s}_ns005", "DM3": "gt_p4_dm3_{s}_ns005"}


def hap_thu(rows: list, le: float = LE) -> tuple:
    """(dong giu, dong xoa bi bo)."""
    xoa = lambda r: r.get("via") == "ranh_gioi_xoa"  # noqa: E731
    G = [(r["start"] - le, r["end"] + le) for r in rows if r.get("kind") == "segment" and not xoa(r) and r.get("level2") == "03_ghep_giong_that"]
    giu, bo = [], []
    for r in rows:
        (bo if xoa(r) and any(a <= (r["start"] + r["end"]) / 2 <= b for a, b in G) else giu).append(r)
    return giu, bo


def selftest():
    g = {"kind": "segment", "level2": "03_ghep_giong_that", "via": "ranh_gioi_ghep", "start": 2.0, "end": 4.0}
    x = lambda t: {"kind": "segment", "level2": "03_ghep_giong_that", "via": "ranh_gioi_xoa", "start": t - .25, "end": t + .25}  # noqa: E731
    giu, bo = hap_thu([g, x(1.6), x(1.8), x(3.0), x(4.29), x(4.4)]); assert len(bo) == 3 and len(giu) == 3, (len(giu), len(bo))
    assert hap_thu([x(1.0)])[1] == [] and hap_thu([g])[0] == [g]; print("selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--md"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4 import common as C
    F9.PHAN_VI, F.TACH_XOA = "higher", True; R = {}; DEM = {}
    for arm, bd in ARMS.items():
        for s in SEEDS:
            b = bd.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
            src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
            sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
            for hm in (0, 1):
                ctx._r3.clear(); u = wx.giai_ma("A2X"); goc = F9.Ctx9.rows03; bo_all = {}
                if hm:
                    def r03(self, f, goc=goc, bo_all=bo_all):
                        out = {}
                        for i, rows in goc(self, f).items():
                            out[i], bo_all[i] = hap_thu(list(rows))
                        return out
                    F9.Ctx9.rows03 = r03
                try:
                    rec = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
                finally:
                    F9.Ctx9.rows03 = goc; u()
                for lg in sets:
                    c = KCD._chi([rec[i] for i in sets[lg]]); R[(arm, hm, s, lg)] = {k: float(c[k]) for k in K} | {"vg": c["vg"], "v03": c["v03"]}
                    if hm:                                                 # dong xoa bi hap thu: dung (co moc xoa that trong +-0,5 s) / sai
                        d = sa = 0
                        for i in sets[lg]:
                            js = C.joints2(ctx.items[i]["meta"])[1]
                            for r in bo_all.get(i, []):
                                t = (r["start"] + r["end"]) / 2; ok = any(abs(t - j) <= 0.5 for j in js); d += ok; sa += not ok
                        DEM[(arm, s, lg)] = (d, sa)
                print(arm, s, "HM" if hm else "A2X", {lg: round(R[(arm, hm, s, lg)]["7b"], 4) for lg in sets}, {lg: DEM.get((arm, s, lg)) for lg in sets} if hm else "", flush=True)
            del ctx
    L = ["# N1124 — HM: hấp thụ dòng xoá nằm trên đoạn ghép đã báo (thước cuối, TB 3 nền; cổng `lanes/P4/moi_1116/BAO_LS.md`)", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| bản | " + " | ".join(K) + " | vg / v03 (tổng 3 nền) | 7b theo nền | dòng xoá bị hấp thụ: gần mối xoá thật / không (tổng 3 nền) |", "|---|" + "---|" * (len(K) + 3)]
        for arm in ARMS:
            for hm in (0, 1):
                m = [R[(arm, hm, s, lg)] for s in SEEDS]; dm = [DEM[(arm, s, lg)] for s in SEEDS] if hm else None
                L.append(f"| {arm}{' + HM' if hm else ''} | " + " | ".join((f"{100 * np.mean([x[k] for x in m]):.2f} %" if k == "4" else f"{np.mean([x[k] for x in m]):.4f}") for k in K)
                         + f" | {sum(x['vg'] for x in m)} / {sum(x['v03'] for x in m)} | " + " / ".join(f"{x['7b']:.3f}" for x in m) + " | " + (f"{sum(x[0] for x in dm)} / {sum(x[1] for x in dm)}" if hm else "—") + " |")
        L.append("")
    s = "\n".join(L); print(s); open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")
    json.dump({"|".join(map(str, k)): v for k, v in R.items()}, open(os.path.join(KHO, "experts", "P4", "cache", "n1124_day_a1", "hm.json"), "w"))
