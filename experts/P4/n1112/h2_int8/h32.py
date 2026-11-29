# -*- coding: utf-8 -*-
"""H2' (CONTEXT #246): than XLS-R INT8 (phan chung, P0 dua hs[0] int8 qua ctx) + DAU FT-4v FP32 (nhanh rieng cua P4; hop dong P0 13/11 cho
phep "int8 hoac fp32 tren CPU", khong tran RTF lane). Y het q06_i8_day (trich -> gop -> ft3_ghep -> cham_bo_moi verify -> day -> ghep_thu), chi doi
FTHead(int8=False) va hau to "h" thay "q" de KHONG ghi de tep int8 cu.
  trich --fold k --shard j --nshard m   -> cache/n1112_h32/<tag>h_f{k}_s{j}of{m}.pkl  (tag ft4v, ft4vs1, ft4vs2; than chay 1 lan)
  gop --tag ft4v --nshard m             -> .tmp_v6/cache/boundary_oof_<tag>h_f{k}.pkl (tep MOI)
  day --seed vft4v                      -> oof/h32_<seed>.pkl (= day.day tren nen vft4<..>h, g 0,1)
  bao                                   -> dem/N1112_H32.md (wx.bao: STACK = REF int8 gt_p4_q06i8d, H32 = gt_p4_h32)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1112_h32")
TAGS = ("ft4v", "ft4vs1", "ft4vs2")
NEN = {"vft4v": "vft4vh", "vft4vs1": "vft4vs1h", "vft4vs2": "vft4vs2h"}


def trich(fold: int, j: int, m: int) -> None:
    from experts.P4.n1111.q06_i8_day import day as DAY
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    sys.path.insert(0, I8.HT)
    from v6.product.fthead import FTHead
    os.makedirs(CD, exist_ok=True)
    ds = I8.chia(I8.ds_tep(fold), j, m)
    mq, L12, ln, fx = I8.nap()
    Hs = {t: FTHead(os.path.join(I8.CACHE, f"ft_{t}_f{fold}.pt"), L12, ln, int8=False) for t in TAGS}
    assert all(H.first == 0 and len(H.layers) == 12 for H in Hs.values())
    out, t0, dur = {t: {} for t in TAGS}, time.time(), 0.0
    for n, (i, w) in enumerate(ds):
        y = I8.doc(w); dur += len(y) / I8.SR
        for t, p in DAY.diem_n(mq, Hs, fx, y).items():
            out[t][i] = p.astype(np.float16)
        if n % 25 == 0:
            print(f"  {n}/{len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    for t in TAGS:
        p = os.path.join(CD, f"{t}h_f{fold}_s{j}of{m}.pkl")
        pickle.dump(out[t], open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich h32 fold {fold} shard {j}/{m}: {len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s")


def gop(tag: str, m: int) -> None:
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    rows = []
    for k in range(5):
        orig = pickle.load(open(os.path.join(I8.CACHE, f"boundary_oof_{tag}_f{k}.pkl"), "rb"))
        ds = dict(I8.ds_tep(k)); new = {}
        for j in range(m):
            new.update(pickle.load(open(os.path.join(CD, f"{tag}h_f{k}_s{j}of{m}.pkl"), "rb")))
        thieu = sorted(set(ds) - set(new)); assert not thieu, f"fold {k}: thieu {len(thieu)} tep"
        dm = np.array([I8.lech(new[i], orig[i])[0] for i in new])
        out = dict(orig); out.update(new)
        p = os.path.join(I8.CACHE, f"boundary_oof_{tag}h_f{k}.pkl")
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        rows.append(f"| {tag} | {k} | {len(new)} | {np.median(dm):.4f} | {np.percentile(dm, 99):.4f} | {dm.max():.4f} |")
    print("| tag | fold | tep | max|Δp| cot ghep vs OOF fp16: trung vi | p99 | max |\n" + "\n".join(rows))


def day(seed: str) -> None:
    from experts.P4.n1111.q06_i8_day import day as DAY
    DAY.day(NEN[seed], f"h32_{seed}", 0.1)


def bao() -> None:
    from experts.P4.n1111.q02_req10_en import wx
    wx.ARMS = (("STACK", "gt_p4_q06i8d_{s}_ns005", "A2X"), ("H32", "gt_p4_h32_{s}_ns005", "A2X"))
    _bd = wx.ba_dong
    wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))
    md = os.path.join(KHO, "experts", "P4", "dem", "N1112_H32.md")
    wx.bao(argparse.Namespace(out=md, limit=0, smoke=False, seeds=list(wx.SEEDS), ba=True, dai=False))
    t = open(md, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK",
                                                   "# H32: thân int8 + đầu FT-4v fp32 (H32) so với thân + đầu int8 (STACK = REF int8 q06i8d)", 1)
    open(md, "w", encoding="utf-8").write(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["trich", "gop", "day", "bao"])
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=8)
    ap.add_argument("--tag", default="ft4v"); ap.add_argument("--seed", default="vft4v")
    a = ap.parse_args()
    {"trich": lambda: trich(a.fold, a.shard, a.nshard), "gop": lambda: gop(a.tag, a.nshard), "day": lambda: day(a.seed), "bao": bao}[a.buoc]()
