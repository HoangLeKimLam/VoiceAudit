# -*- coding: utf-8 -*-
"""F3 (HUONG_FABLE_1311, CONTEXT #252): nen chinh thuc H32 (than int8 + dau FT-4v fp32; oof vft4v{,s1,s2}h) — DUNG LAI bang ung vien + diem thanh vien
tren CHINH dinh cua nen H32 (het lech bang fp -> 7 % dinh khong duoc cham lai). Mo hinh thanh vien KHONG hoc lai: dung m{,_s1,_s2}_f<k>.pt cua
a1 / a2z (OOF dung fold). Ghi theo bo cuc a1 / a2z de thanh_vien.gop / day.day dung nguyen (chi doi env M01_CD).
  ung        -> <D0>/ung.pkl (nhu a1.ung nhung NENS = nen H32, KHONG cache mel)
  suy --fold k (GPU) -> <D0>/pred{,_s1,_s2}_f<k>.npy + <D0>/a2z/pred{,_s1,_s2}_f<k>.npy
  bag        -> <DB>/ung.pkl + <DB>/pred_f*.npy + <DB>/a2z/pred_f*.npy = TB logit 3 seed (bag3)
Sau do: M01_CD=<D0|DB> python -m experts.P4.n1111.q06_i8_day.day day --nen vft4v<..>h --ra <ten> --g 0.1"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

D0 = os.path.join(C.P4, "cache", "n1113_f3_h32")
DB = os.path.join(C.P4, "cache", "n1113_f3_h32_bag3")
GOC = os.path.join(C.P4, "cache", "n1111_m01_nen_vi")
NENS = ("vft4vh", "vft4vs1h", "vft4vs2h")
TAGS = ("", "_s1", "_s2")


def ung() -> None:
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    os.makedirs(os.path.join(D0, "a2z"), exist_ok=True)
    items = C.items_nat()
    V = {n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb")) for n in NENS}
    ids = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it.get("wav")
                 and it["meta"].get("lang") in ("vi", "en") and all(i in v for v in V.values()))
    R = {k: [] for k in ("id", "t", "y", "yx", "fold", "vi", "real", "vss", "k")}
    for i in ids:
        it = items[i]; T = min(len(v[i]) for v in V.values())
        ts = np.unique(np.concatenate([A1.dinh(np.asarray(v[i], np.float32)[:T, 0]) for v in V.values()]))
        g, xo = C.joints2(it["meta"])
        for t in ts:
            R["id"].append(i); R["t"].append(int(t)); R["k"].append(0); R["fold"].append(int(it["fold"]))
            R["y"].append(int(any(abs(t * C.DT - j) <= C.TOL for j in g))); R["yx"].append(int(any(abs(t * C.DT - j) <= C.TOL for j in xo)))
            R["vi"].append(it["meta"].get("lang") == "vi"); R["real"].append(bool(it["real"])); R["vss"].append(it["meta"].get("source") == "vss")
    tab = {k: np.array(v) for k, v in R.items()}
    tab["wav"] = {i: items[i]["wav"] for i in ids}
    pickle.dump(tab, open(os.path.join(D0, "ung.pkl"), "wb"))
    old = pickle.load(open(os.path.join(GOC, "ung.pkl"), "rb"))
    so = set(zip(old["id"].tolist(), old["t"].tolist())); sn = set(zip(tab["id"].tolist(), tab["t"].tolist()))
    print(f"ung H32: {len(ids)} tep, {len(tab['id'])} ung vien (bang fp cu {len(old['id'])}; trung {len(so & sn)}, moi {len(sn - so)})")


def suy(fold: int) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(1)
    tab = pickle.load(open(os.path.join(D0, "ung.pkl"), "rb")); F = A1.fe(); t0 = time.time()
    ms = {}
    for tg in TAGS:
        a = A1.mo_hinh(dev); a.load_state_dict(torch.load(os.path.join(GOC, f"m{tg}_f{fold}.pt"), map_location=dev, weights_only=True)); ms["a1" + tg] = a.eval()
        z = AZ.mo_hinh(dev, nap=False); z.load_state_dict(torch.load(os.path.join(GOC, "a2z", f"m{tg}_f{fold}.pt"), map_location=dev, weights_only=True)); ms["zf" + tg] = z.eval()
    sel = np.where(tab["fold"] == fold)[0]; P = {m: np.full(len(sel), np.nan) for m in ms}
    pos = {k: j for j, k in enumerate(sel)}
    ids = list(dict.fromkeys(tab["id"][sel].tolist()))
    with torch.no_grad():
        for n, i in enumerate(ids):
            r = sel[tab["id"][sel] == i]; ts = tab["t"][r]; x = A1.doc_wav(tab["wav"][i])
            w1, s1, k1 = A1.cua_so(len(x), ts); w2, s2, k2 = AZ.cua_so(len(x), ts)
            if w1 == A1.L:
                M = torch.from_numpy(A1.mel(F, [x[s:s + w1] for s in s1]).astype(np.float16).astype(np.float32)).to(dev); kk = torch.from_numpy(k1).to(dev)
                for tg in TAGS:
                    o = ms["a1" + tg](M, kk).cpu().numpy()
                    for j, k in enumerate(r):
                        P["a1" + tg][pos[k]] = o[j]
            if w2 == AZ.L:
                Fz = AZ.fbank([x[s:s + w2] for s in s2]); fb = np.zeros((len(ts), 200, 80), np.float16); fb[:, : Fz.shape[1]] = Fz[:, :200]
                fb = torch.from_numpy(fb.astype(np.float32)).to(dev); kz = torch.from_numpy(AZ.k_ra(k2)).to(dev)
                for tg in TAGS:
                    o = ms["zf" + tg](fb, kz).cpu().numpy()
                    for j, k in enumerate(r):
                        P["zf" + tg][pos[k]] = o[j]
            if n % 500 == 0:
                print(f"  fold {fold}: {n}/{len(ids)} tep, {time.time() - t0:.0f}s", flush=True)
    for tg in TAGS:
        np.save(os.path.join(D0, f"pred{tg}_f{fold}.npy"), np.stack([sel, P["a1" + tg]]).astype(np.float64))
        np.save(os.path.join(D0, "a2z", f"pred{tg}_f{fold}.npy"), np.stack([sel, P["zf" + tg]]).astype(np.float64))
    print(f"suy fold {fold}: {len(sel)} ung vien, thieu a1 {np.isnan(P['a1']).sum()}, zf {np.isnan(P['zf']).sum()}, {time.time() - t0:.0f}s")


def bag() -> None:
    os.makedirs(os.path.join(DB, "a2z"), exist_ok=True)
    shutil.copy2(os.path.join(D0, "ung.pkl"), os.path.join(DB, "ung.pkl"))
    for sub in ("", "a2z"):
        for f in range(5):
            xs = [np.load(os.path.join(D0, sub, f"pred{tg}_f{f}.npy")) for tg in TAGS]
            assert all(np.array_equal(xs[0][0], x[0]) for x in xs)
            np.save(os.path.join(DB, sub, f"pred_f{f}.npy"), np.stack([xs[0][0], np.mean([x[1] for x in xs], 0)]))
    print("bag3 ->", DB)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["ung", "suy", "bag"]); ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    {"ung": ung, "suy": lambda: suy(a.fold), "bag": bag}[a.buoc]()
