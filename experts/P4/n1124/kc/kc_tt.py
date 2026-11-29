# -*- coding: utf-8 -*-
"""KC bo thuc te (lanes/P4/moi_1116/BAO_KC.md): harness v18.tt_bang nhu dm_tt.py; COT XOA = dm.ra_cot(TB logit 3 LoRA) [x LOAI neu kcl] x KC.
  gop  --ban kc|kcl --bo ...   -> cache/n1116_thuc_te/ft/day_ft_<ban>_<bo>.pkl {id: (L, loai | None, kc)}
  chay --ban kc|kcl --md M --bo ...  -> bang + cache/n1118_vong/tt_rows_<ban>.json
  cong --ban kc|kcl --lg vi|en --md M  -> muc 5-7 (dm_tt.cong) + muc 8 (vlsp2 / fosd vi vu oan <= ung vien + 1)"""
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
        D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{b}.pkl"), "rb")) for t in tags]; K = pickle.load(open(os.path.join(TT, f"day_ft_kc_{b}.pkl"), "rb"))
        Lo = pickle.load(open(os.path.join(TT, f"day_ft_loai_{b}.pkl"), "rb")) if a.ban == "kcl" else None; out = {}
        for i in set(D[0]).intersection(*D[1:]) & set(K) & (set(Lo) if Lo is not None else set(K)):
            v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v)
            out[i] = (np.mean([x[:m] for x in v], 0).astype(np.float32), None if Lo is None else np.asarray(Lo[i], np.float32), np.asarray(K[i], np.float32))
        p = os.path.join(TT, f"day_ft_{a.ban}_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop {a.ban} {b}: {len(out)} tep (thieu {len(D[0]) - len(out)})", flush=True)


def chay(a) -> None:
    import ap as AP
    import dm
    import bao_kv as B
    Q = json.load(open(os.path.join(OOF, "dm3_q75.json"))); qtb = {lg: float(np.mean([Q[f"{lg}|{f}"] for f in range(5)])) for lg in ("vi", "en")}

    def ftbe(r, lang, ftd, fold, H, M):
        if ftd is None or lang not in qtb:
            return np.asarray(r["P"], np.float32)[:, 1]
        c = dm.ra_cot(ftd[0], Q.get(f"{lang}|{fold}", qtb[lang]))
        if ftd[1] is not None:
            c = AP.ap_dung(c, ftd[1])
        return AP.ap_dung(c, ftd[2])
    B.FT = types.SimpleNamespace(FD=TT, TAG=f"_{a.ban}", HSF=os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json"), ftbe=ftbe)
    goc = B.tt.oof
    B.tt.oof = lambda n: goc(a.ban if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ban, cong=[]))


def cong(a) -> None:
    import dm_tt
    dm_tt.cong(argparse.Namespace(ra=a.ban, lg=a.lg, md=a.md))
    VC = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong")
    R0 = json.load(open(os.path.join(VC, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(VC, f"tt_rows_{a.ban}.json"))); ok = True; s = []
    for b in ("p4_that_ngoai_vlsp2", "p4_that_ngoai_fosd"):
        k = f"{b}|FBGE_FTBE"; x0, x1 = R0[k][3], R1[k][3]; ok &= x1[0] - x0[0] <= 1; s.append(f"{b} {x0[0]}/{x0[1]} → {x1[0]}/{x1[1]}")
    L = [f"- 8. vu oan vi vlsp2 / fosd mỗi bộ ≤ ứng viên + 1: {'; '.join(s)} {'✅' if ok else '❌'}", "", "(Kết luận cuối = cả mục 5–7 ở trên VÀ mục 8.)", ""]
    print("\n".join(L)); open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop", "chay", "cong"]); ap.add_argument("--ban", required=True, choices=["kc", "kcl"])
    ap.add_argument("--md"); ap.add_argument("--bo", nargs="+", default=[]); ap.add_argument("--lg", default="vi")
    a = ap.parse_args(); {"gop": gop, "chay": chay, "cong": cong}[a.cmd](a)
