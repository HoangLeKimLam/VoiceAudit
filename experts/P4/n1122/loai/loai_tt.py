# -*- coding: utf-8 -*-
"""LOAI bo thuc te (BAO_LOAI.md buoc 2): harness v18.tt_bang (bao_kv, tau vi bo VSS, nen vft4v, ban FBGE_FTBE),
cot xoa = cot ung vien (ft8_tt.ftbe tren day_ft_w6b2m3_<bo>) roi ap.ap_dung voi diem day day_ft_loai_<bo>.
  gop  --bo ...          -> cache/n1116_thuc_te/ft/day_ft_w6b2m3l_<bo>.pkl {id: (ung vien, loai)}
  chay --md M --bo ...   -> bang + cache/n1118_vong/tt_rows_w6b2m3l.json"""
import argparse, os, pickle, sys, types
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1", "experts/P4/n1122/loai"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft")


def gop(a) -> None:
    for b in a.bo:
        U = pickle.load(open(os.path.join(TT, f"day_ft_w6b2m3_{b}.pkl"), "rb")); L = pickle.load(open(os.path.join(TT, f"day_ft_loai_{b}.pkl"), "rb"))
        out = {i: (np.asarray(U[i], np.float32), np.asarray(L[i], np.float32)) for i in U if i in L}
        p = os.path.join(TT, f"day_ft_w6b2m3l_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop {b}: {len(out)} tep (thieu {len(U) - len(out)})", flush=True)


def chay(a) -> None:
    import ap as AP
    import bao_kv as B
    import ft8_tt

    def ftbe(r, lang, ftd, fold, H, M):
        if ftd is None:
            return np.asarray(r["P"], np.float32)[:, 1]
        return AP.ap_dung(ft8_tt.ftbe(r, lang, ftd[0], fold, H, M), ftd[1])
    B.FT = types.SimpleNamespace(FD=TT, TAG="_w6b2m3l", HSF=os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json"), ftbe=ftbe)
    goc = B.tt.oof
    B.tt.oof = lambda n: goc("w6b2m3l_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_w6b2m3l", cong=[]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop", "chay"]); ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", required=True)
    a = ap.parse_args(); {"gop": gop, "chay": chay}[a.cmd](a)
