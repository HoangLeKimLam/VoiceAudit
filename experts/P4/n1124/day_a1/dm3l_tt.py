# -*- coding: utf-8 -*-
"""DM3L bo thuc te (lanes/P4/moi_1116/BAO_LS.md, 24/11): harness v18.tt_bang nhu dm_tt.py, COT XOA = ap.ap_dung(dm.ra_cot(TB logit 3 LoRA), logit LOAI).
  gop  --bo ...          -> cache/n1116_thuc_te/ft/day_ft_dm3l_<bo>.pkl {id: (TB logit _w6b2 x3, logit loai)}
  chay --md M --bo ...   -> bang + cache/n1118_vong/tt_rows_dm3l.json      (cong: dm_tt.py cong --ra dm3l --lg vi)"""
import argparse, json, os, pickle, sys, types
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1", "experts/P4/n1122/day_tb", "experts/P4/n1122/loai"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft"); OOF = os.path.join(KHO, "experts", "P4", "oof")


def gop(a) -> None:
    tags = json.load(open(os.path.join(OOF, "dm3_q75.json")))["tags"]
    for b in a.bo:
        D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{b}.pkl"), "rb")) for t in tags]; Lo = pickle.load(open(os.path.join(TT, f"day_ft_loai_{b}.pkl"), "rb")); out = {}
        for i in set(D[0]).intersection(*D[1:]) & set(Lo):
            v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v); out[i] = (np.mean([x[:m] for x in v], 0).astype(np.float32), np.asarray(Lo[i], np.float32))
        p = os.path.join(TT, f"day_ft_dm3l_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop dm3l {b}: {len(out)} tep (thieu {len(D[0]) - len(out)})", flush=True)


def chay(a) -> None:
    import ap as AP
    import dm
    import bao_kv as B
    Q = json.load(open(os.path.join(OOF, "dm3_q75.json"))); qtb = {lg: float(np.mean([Q[f"{lg}|{f}"] for f in range(5)])) for lg in ("vi", "en")}

    def ftbe(r, lang, ftd, fold, H, M):
        if ftd is None or lang not in qtb:
            return np.asarray(r["P"], np.float32)[:, 1]
        return AP.ap_dung(dm.ra_cot(ftd[0], Q.get(f"{lang}|{fold}", qtb[lang])), ftd[1])
    B.FT = types.SimpleNamespace(FD=TT, TAG="_dm3l", HSF=os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json"), ftbe=ftbe)
    goc = B.tt.oof
    B.tt.oof = lambda n: goc("dm3l" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_dm3l", cong=[]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop", "chay"]); ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", required=True)
    a = ap.parse_args(); {"gop": gop, "chay": chay}[a.cmd](a)
