# -*- coding: utf-8 -*-
"""05/12 toi (N1205_LUOI_DU.md muc 4): MULCQG tren 18 bo thuc te, nen DU = driver cua agent bo thuc te DU (experts/P4/n1205/tt_du/du.py tt,
chi import, khong sua) + DUNG HAI thay doi cua luoi_tt.chay --luoi: (1) OOF natvi cot xoa (nguong harness) = h6w6b2m3mulcqg_vft4v (DU, 9c_lc_10);
(2) bo_diem FBG_FTBE: tep vi cong luoi tai dinh H6 (r["h6"]["D"] cua P DU) = luoi_tt.tang (Z0 theo fold tu bang ung vien DU, bo_ghep theo nguong ghep harness).
CHAY TRONG CAY (ban chep sed cua file nay + luoi_tt.py + cuc_bo.py trong <cay>/experts/P4/n1205/luoi_codec; can lien ket cache n1205_luoimu{,_tt}).
  python luoi_tt_du.py --ten mulcqg_du --md M [--ghep h]   -> <cay>/experts/P4/cache/n1205_tt_du/tt_rows_<ten>.json + bat_<ten>.json
  TT_CAY=<kho goc> python luoi_tt_du.py --cu --out D --ten mulcqgcu --md M   -> kiem driver: phai trung tt_rows_mulcqg cua 91_lc_92 (18 bo)"""
import argparse
import collections
import os
import sys


GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
NAT = "h6w6b2m3mulcqg_vft4v"


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ten", default="mulcqg_du"); ap.add_argument("--md", required=True); ap.add_argument("--ghep", default="h")
    ap.add_argument("--cu", action="store_true"); ap.add_argument("--out", default="")     # kiem driver tren CU (TT_CAY = kho goc): phai trung tt_rows_mulcqg (91_lc_92)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1205/tt_du"))
    import du
    if a.out:
        du.OUT = os.path.abspath(a.out)
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    import bao_kv as B
    import luoi_tt as LT
    import tt
    goc = B.tt.oof
    B.tt.oof = lambda n_: goc(NAT if n_ == "h6w6b2m3_vft4v" else n_)    # du.tt_ doi h6ftbe_vft4v -> h6w6b2m3_vft4v; harness khong goi ten nay o cho khac
    CB, _, _, Z = LT.z0(); print(f"Z0 theo fold: {Z}", flush=True); d0 = B.bo_diem

    def bo_diem(ban, bo):                                                   # = luoi_tt.chay (--luoi)
        P = d0(ban, bo)
        if ban != "FBG_FTBE" or not P:
            return P
        G, R, tb, th = LT.nap(bo), tt.gop_bo(bo), tt.tep_bo(bo), B.muc_nat("FBGE_FTBE")[0]; n = collections.Counter()
        for i, sc in P.items():
            if str(tb[i][1].get("lang", ""))[:2] != "vi":
                continue
            if i not in G or R[i].get("h6") is None:
                n["vi_thieu_luoi_h6"] += 1; continue
            f = tb[i][2]; sc[:, 1] = LT.tang(CB, sc[:, 1].copy(), R[i]["h6"]["D"], G[i], Z[f], sc[:, 0].copy(), th[("vi", f)][0], n)
        print(f"  luoi {bo}: {dict(n)}", flush=True)
        return P
    B.bo_diem = bo_diem
    try:
        du.tt_(argparse.Namespace(ten=a.ten, md=a.md, cu=a.cu, ghep=a.ghep))
    except SystemExit:                                                      # --cu: du.tt_ so voi NEN w6b2m3lt0 -> lech la dung (co luoi); kiem o duoi
        pass
    if a.cu:
        import json
        x, y = (json.load(open(p)) for p in (os.path.join(GOC, "experts/P4/cache/n1118_vong/tt_rows_mulcqg.json"), os.path.join(du.OUT, f"tt_rows_{a.ten}.json")))
        k = [q for q in x if q.endswith("|FBGE_FTBE")]; l_ = [q for q in k if x[q] != y.get(q)]
        print(f"driver luoi CU vs tt_rows_mulcqg (91_lc_92): {len(k) - len(l_)}/{len(k)} bo khop; lech {l_}", flush=True)
        sys.exit(1 if l_ else 0)


if __name__ == "__main__":
    main()
