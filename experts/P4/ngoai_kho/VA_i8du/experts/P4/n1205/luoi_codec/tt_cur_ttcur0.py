# -*- coding: utf-8 -*-
"""10/12 TTCUR (CONTEXT #579) buoc B — CHAY TRONG CAY (chep KHONG sed vao <cay>/experts/P4/n1205/luoi_codec, canh luoi_tt_du.py):
= luoi_tt_du.py (cot MULCQG tren bo thuc te) + du.tt_ --a2x (A2X + A1R MULCQG) + them dong LEN (ev_<lg>.pkl cua ttq.py) vao dong A2X tung tep.
  TT_CAY=$PWD python tt_cur.py --za1 <giai_ma_hoc_w6b2m3mulcqg_vft4v_ns005.pkl> --ten ttcur --md M"""
import argparse, collections, os, pickle, sys
import numpy as np
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
EVD = "/data/work/longvnm/local/" + "VoiceAudit_longvnm/experts/P4/cache/n1210_ttcur"
NAT = "h6w6b2m3mulcqg_vft4v"
GH = {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_ghep"}
XO = {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_xoa"}
DT, W = 0.02, 0.25


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ten", default="ttcur"); ap.add_argument("--md", required=True); ap.add_argument("--za1", required=True)
    ap.add_argument("--khong_len", action="store_true"); a = ap.parse_args()
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1205/tt_du"))
    import du
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    import bao_kv as B
    import luoi_tt as LT
    import tt
    from v6.natural import req_check as RC
    goc = B.tt.oof
    B.tt.oof = lambda n_: goc(NAT if n_ == "h6w6b2m3_vft4v" else n_)
    CB, _, _, Z = LT.z0(); print(f"Z0 theo fold: {Z}", flush=True); d0 = B.bo_diem

    TH = []

    def th_nat():                                                           # = bao_kv.muc_nat("FBGE_FTBE")[0] KHONG qua ket_tep (A2X chua giai natvi luc bo_diem chay)
        if not TH:
            items = B.C.items_nat(); S_ = B.nat("FBGE_FTBE")
            real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in B.C.NAT and it["cfg"] == "goc" and it["real"]
                    and not (it["meta"]["lang"] == "vi" and it["meta"].get("source") == "vss" and not os.environ.get("KV_GIU_VSS"))}
            TH.append(B.DK.nguong(S_, real))
        return TH[0]

    def bo_diem(ban, bo):                                                   # = luoi_tt_du.bo_diem (cot xoa MULCQG cho tep vi)
        P = d0(ban, bo)
        if ban != "FBG_FTBE" or not P:
            return P
        P = {i: np.array(v, np.float32, copy=True) for i, v in P.items()}  # bo_fbg lru_cache: KHONG cong luoi chong len mang dang cache
        G, R, tb, th = LT.nap(bo), tt.gop_bo(bo), tt.tep_bo(bo), th_nat(); n = collections.Counter()
        for i, sc in P.items():
            if str(tb[i][1].get("lang", ""))[:2] != "vi":
                continue
            if i not in G or R[i].get("h6") is None:
                n["vi_thieu_luoi_h6"] += 1; continue
            f = tb[i][2]; sc[:, 1] = LT.tang(CB, sc[:, 1].copy(), R[i]["h6"]["D"], G[i], Z[f], sc[:, 0].copy(), th[("vi", f)][0], n)
        print(f"  luoi {bo}: {dict(n)}", flush=True)
        return P
    B.bo_diem = bo_diem

    EV = {}
    if not a.khong_len:
        for lg in ("vi", "en"):
            EV.update({i: v["ev"] for i, v in pickle.load(open(os.path.join(EVD, f"ev_{lg}.pkl"), "rb"))["tep"].items() if v["ev"]})
    ar0 = du.a2x_rows

    def a2x_rows(ctx, za1, q=0.005):
        R, T = ar0(ctx, za1, q); n = collections.Counter()
        for i, ev in EV.items():
            if i not in ctx.PB:
                continue
            lg, f = ctx.lang[i], ctx.fold[i]; P = ctx.PB[i]; tg, tx = T[(lg, f)]; rows = list(R.get(i) or []); k = 0
            for typ, t1, t2 in ev:
                if lg == "vi" and typ == "xoa":                             # R1: su kien mot lan doi ma cot ghep vuot nguong >= cot xoa -> bo
                    a_, b_ = max(int((t1 - W) / DT), 0), min(int((t1 + W) / DT) + 1, len(P))
                    if b_ > a_ and float((P[a_:b_, 0] - tg).max()) >= float((P[a_:b_, 1] - tx).max()):
                        n["r1_bo"] += 1; continue
                if typ == "ghep":
                    if any(RC.row_type(x) == "ghep" and RC.is_segment(x) and float(x["start"]) <= t2 + 0.5 and float(x["end"]) >= t1 - 0.5 for x in rows):
                        n["ghep_trung"] += 1; continue
                    rows.append({**GH, "start": t1, "end": t2})
                else:
                    if any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.joint_dist(t1, x) <= 0.5 for x in rows):
                        n["xoa_trung"] += 1; continue
                    rows.append({**XO, "start": max(0.0, t1 - 0.25), "end": t1 + 0.25})
                n[f"them_{lg}_{typ}"] += 1; k += 1
            if k:
                n[f"tep_{lg}"] += 1
                R[i] = sorted(rows, key=lambda x: float(x["start"]) if x.get("start") is not None else -1)
        print(f"len them: {dict(n)}", flush=True)
        return R, T
    du.a2x_rows = a2x_rows
    du.tt_(argparse.Namespace(ten=a.ten, md=a.md, cu=False, ghep="h", a2x=a.za1))


if __name__ == "__main__":
    main()
