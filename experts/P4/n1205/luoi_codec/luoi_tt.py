# -*- coding: utf-8 -*-
"""05/12 (CONTEXT #461): MULCQG (luoi cuc bo --mu --z0q 0.99 --bo_ghep --lam 1, qua cong natvi) tren BO THUC TE, cong DAT TRUOC = muc 5-7
BAO_DAY_TB nhu DM3L (dm_tt.py cong --lg vi), so ung vien W6B2M3. Harness = 9b3_40_tt.job (v18.tt_bang, bao_kv, ft8_tt _w6b2m3, ban FBGE_FTBE, nen vft4v).
Luat = cuc_bo.dung, KHONG doi gi: tai moi dinh H6 (r["h6"]["D"] cua tt.gop_bo, = bang ung vien natvi) cua tep vi, d = argmax cot xoa trong t +-2 khung;
z = max 4 gia thuyet codec trong +-0,5 s; bo neu cot ghep (FBGE cot 0) trong +-0,5 s >= nguong ghep cua chinh harness (lang, fold k);
logit + max(0, z - Z0[fold k]) (cuc_bo.cong). Z0 theo fold tinh lai bang cuc_bo.z0_fold tren luoi natvi (khong chinh lai; kiem == log 91_lc_80).
Nguong natvi cua harness: OOF h6w6b2m3mulcqg_vft4v (nhu ung vien dung h6w6b2m3_vft4v). Chi tep vi (luoi en da dong).
  trich --shard j --nshard m [--bo ...]   (GPU) -> cache/n1205_luoimu_tt/<bo>_s{j}of{m}.pkl {id: [(rate, N, hop, z f16) x 4]}
  kiem                                    -> phat lai natvi: tang() == h6w6b2m3mulcqg_vft4v (moi tep luoi, 3 seed), so nguong ghep harness / thuoc cuoi
  chay --ten T --nat OOF [--luoi] --md M  -> bang + cache/n1118_vong/tt_rows_<T>.json"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop",
          "experts/P4/h6i8_v1", "experts/P4/n1205/luoi_codec"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1205_luoimu_tt")
DT = 0.02
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731  (= cuc_bo.dung)


def vi_bo(b: str) -> dict:
    import tt
    tb, R = tt.tep_bo(b), tt.gop_bo(b)
    return {i: v for i, v in tb.items() if str(v[1].get("lang", ""))[:2] == "vi" and i in R}


def trich(a) -> None:
    import torch
    g = torch.empty(300 << 20, dtype=torch.float32, device="cuda"); del g       # giu ~1,2 GB VRAM ngay khi khoi dong (cache allocator)
    import luoi as L
    import luoi_gpu as LG
    import score as S
    os.makedirs(CD, exist_ok=True); t0, giay = time.time(), 0.0
    for b in a.bo:
        p = os.path.join(CD, f"{b}_s{a.shard}of{a.nshard}.pkl")
        if os.path.exists(p):
            continue
        V = vi_bo(b); out = {}
        for i in sorted(V)[a.shard::a.nshard]:
            x = S.doc_wav(V[i][0]).astype(np.float64); giay += len(x) / 16000
            out[i] = [(rate, N, N / rate, L.z_cat(LG.ma_tran_gpu(L.len_tan(x, rate), rate, N))["z"].astype(np.float16)) for rate, N in LG.H]
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"  {b}: {len(out)} tep vi; tong {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / max(giay, 1):.4f}); VRAM dinh {torch.cuda.max_memory_reserved() >> 20} MiB", flush=True)


def nap(b: str) -> dict:
    S = {}
    for p in glob.glob(os.path.join(CD, f"{b}_s*of*.pkl")):
        S.update(pickle.load(open(p, "rb")))
    return {i: [{"hop": h, "z": z} for _, _, h, z in hs] for i, hs in S.items()}


def z0():
    import cuc_bo as CB
    CB.MU = True
    S, U = CB.nap_luoi(), CB.ung()
    return CB, S, U, CB.z0_fold(S, U, 0.99)


def tang(CB, c0, D, rs, z0_, pg, tg, n) -> np.ndarray:
    """= vong trong cuc_bo.dung (lam 1, --bo_ghep)."""
    c = c0.copy(); T = len(c)
    for t in sorted(set(int(x) for x in D)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, CB.zloc(rs, d * DT - 0.5, d * DT + 0.5) - z0_); n["ung"] += 1
        if pg is not None and pg[max(d - int(0.5 / DT), 0): d + int(0.5 / DT) + 1].max() >= tg:
            n["bo_ghep"] += 1; continue
        n["cong"] += CB.cong(c0, c, d, add, lg)
    return c


def kiem(a) -> None:
    from experts.P4 import common as C
    CB, S, U, Z = z0(); print(f"Z0 theo fold (tinh lai): {Z}", flush=True)
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); ref = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb"))
        PG, TG = CB.nguong_ghep(s); n = collections.Counter(); sai = 0; dmax = 0.0
        for i, r in S.items():
            if i not in o or i not in U:
                continue
            c = tang(CB, np.asarray(o[i], np.float32)[:, 1].copy(), U[i], r, Z[CB.FOLD[i]], PG.get(i), TG.get(i), n)
            dd = np.abs(c.astype(np.float16).astype(np.float32) - np.asarray(ref[i], np.float32)[:, 1]); dmax = max(dmax, float(dd.max())); sai += bool(dd.max() > 0)
        print(f"phat lai natvi {s}: {dict(n)}; tep lech {sai}, max|Δ| {dmax:.2e}", flush=True)
        if s == "vft4v":
            items = C.items_nat(); b0 = collections.defaultdict(set)
            for i, t in TG.items():
                if items[i]["meta"].get("lang") == "vi":
                    b0[items[i]["fold"]].add(round(float(t), 4))
            print(f"nguong ghep thuoc cuoi (vi, fold): {dict(sorted(b0.items()))}", flush=True)
    import bao_kv as B                                                             # cot 0 vi cua FBGE_FTBE == FBG_FTBE (v18 chi doi en)
    goc = B.tt.oof; B.tt.oof = lambda n_: goc("h6w6b2m3mulcqg_vft4v" if n_ == "h6ftbe_vft4v" else n_)
    th = B.muc_nat("FBG_FTBE")[0]
    print(f"nguong ghep harness bao_kv (vi, fold): {[round(th[('vi', f)][0], 4) for f in range(5)]}", flush=True)


def chay(a) -> None:
    import bao_kv as B
    import ft8_tt
    import tt
    import v18
    B.FT = ft8_tt; goc = B.tt.oof
    B.tt.oof = lambda n_: goc(a.nat if n_ == "h6ftbe_vft4v" else n_)
    if a.luoi:
        CB, _, _, Z = z0(); print(f"Z0 theo fold: {Z}", flush=True); d0 = B.bo_diem

        def bo_diem(ban, bo):
            P = d0(ban, bo)
            if ban != "FBG_FTBE" or not P:
                return P
            G, R, tb, th = nap(bo), tt.gop_bo(bo), tt.tep_bo(bo), B.muc_nat("FBGE_FTBE")[0]; n = collections.Counter()
            for i, sc in P.items():
                if str(tb[i][1].get("lang", ""))[:2] != "vi":
                    continue
                if i not in G or R[i].get("h6") is None:
                    n["vi_thieu_luoi_h6"] += 1; continue
                f = tb[i][2]; sc[:, 1] = tang(CB, sc[:, 1].copy(), R[i]["h6"]["D"], G[i], Z[f], sc[:, 0].copy(), th[("vi", f)][0], n)
            print(f"  luoi {bo}: {dict(n)}", flush=True)
            return P
        B.bo_diem = bo_diem
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ten, cong=[]))


BO = ("p4_tepdai_dev_vi p4_tepdai_dev_en p4_vangtruoc p4_that_ngoai_icsi p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_vlsp2 p4_that_ngoai_fosd "
      "p4_that_ngoai_fosd2 p4_that_ngoai_yodas2 p4_that_ngoai_cvvi p4_that_ngoai_datahive p4_suatay_claude p4_suatay_mophong p4_dieukien_kenh p4_catlang_B "
      "p4_xoakhop_mophong p4_tachkenh").split()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "kiem", "chay"]); ap.add_argument("--bo", nargs="+", default=BO)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--ten"); ap.add_argument("--nat")
    ap.add_argument("--luoi", action="store_true"); ap.add_argument("--md")
    a = ap.parse_args(); {"trich": trich, "kiem": kiem, "chay": chay}[a.cmd](a)
