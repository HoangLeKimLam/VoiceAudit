# -*- coding: utf-8 -*-
"""q06_rtf: thanh vien gop muon (m01 A1 whisper, A2 Zipformer) voi G1 = cong p nen >= g va G2 = whisper int8.
  whq  : --fold f -> experts/P4/cache/n1111_q06/whq_pred_f{f}.npy  ([chi so ung vien, du doan int8]; CUNG chi so voi pred_f{f}.npy cua A1,
         mo hinh m_f{f}.pt, Linear cac tang encoder int8 dong nhu thăm dò q06 §3)
  gop  : --nen <oof> --mem wh|whq|zf ... [--g 0.1] --ra <ten> -> experts/P4/oof/<ten>.pkl
         = a1.gop / a2z.gop (lam = 0,5 moi thanh vien, hang so z theo fold tren ung vien tep that vi khong VSS cua fold khac) + cong:
         ung vien co p nen < g giu nguyen diem nen (thanh vien khong chay). Dinh cua nen khong co trong bang ung vien: khop +-1 / +-2 khung.
  kiem : gop(nen vft4v, mem wh, g 0) phai TRUNG oof/m01_nen_vi_vft4v.pkl (max |Δ| <= 1e-3) -> in KIEM_GOP_DAT
  dlogit : chenh logit gop whq - wh tren moi ung vien vi (dieu kien truoc G2: p99 <= 0,5 va max <= 1,0 tren ung vien p nen >= 0,1)
  tile : % ung vien vi chay sau cong, ung vien / s theo tep (cho RTF cuoi)"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1111_q06")
ZCD = os.path.join(A1.CD, "a2z")
LAM = 0.5


def nap_mem(ten: str) -> np.ndarray:
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); p = np.full(len(tab["id"]), np.nan)
    src = {"wh": (A1.CD, "pred_f{f}.npy"), "whq": (CD, "whq_pred_f{f}.npy"), "zf": (ZCD, "pred_f{f}.npy")}[ten]
    for f in range(5):
        a = np.load(os.path.join(src[0], src[1].format(f=f))); p[a[0].astype(int)] = a[1]
    return p


def whq(fold: int) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(CD, exist_ok=True)
    ref = np.load(os.path.join(A1.CD, f"pred_f{fold}.npy")); idx = ref[0].astype(int)
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); M = np.load(os.path.join(A1.CD, "mel.npy"), mmap_mode="r")
    m = A1.mo_hinh("cpu"); m.load_state_dict(torch.load(os.path.join(A1.CD, f"m_f{fold}.pt"), map_location="cpu")); m.eval()
    q = copy.deepcopy(m); q.e.layers = torch.quantization.quantize_dynamic(q.e.layers, {torch.nn.Linear}, dtype=torch.qint8)
    out, chk = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 32):
            b = idx[s:s + 32]; x = torch.from_numpy(np.asarray(M[b], np.float32)); k = torch.from_numpy(tab["k"][b].astype(np.int64))
            out.append(q(x, k).numpy())
            if s < 64:
                chk.append(np.abs(m(x, k).numpy() - ref[1][s:s + 32]).max())
    pr = np.concatenate(out)
    assert max(chk) < 1e-3, f"mo hinh fp32 khong khop pred_f{fold}: {max(chk)}"
    np.save(os.path.join(CD, f"whq_pred_f{fold}.npy"), np.stack([idx.astype(np.float64), pr.astype(np.float64)]))
    print(f"whq fold {fold}: {len(idx)} ung vien; |int8 - fp32| TB {np.abs(pr - ref[1]).mean():.4f} max {np.abs(pr - ref[1]).max():.4f}; kiem fp32 {max(chk):.2e}")


def he_so(tab, lv, ok, mems) -> np.ndarray:
    """add[k] = sum_j LAM * (p99 - trung vi)_nen * z_j  (hang so theo fold, tep that vi khong VSS cua fold khac) — nhu a2z.gop / a1.gop."""
    thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
    add = np.zeros(len(lv))
    for f in range(5):
        r = thatvi & (tab["fold"] != f); mf = tab["fold"] == f
        sv = np.percentile(lv[r], 99) - np.median(lv[r])
        for x in mems:
            add[mf] += LAM * sv * (x[mf] - np.median(x[r])) / (np.percentile(x[r], 99) - np.median(x[r]))
    return add


def gop(nen: str, mem: list, g: float, ra: str) -> dict:
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat()
    mems = [nap_mem(t) for t in mem]
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in mems], 0)
    add = he_so(tab, lv, ok, mems)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    out, n = {}, {"thay": 0, "cong_bo": 0, "khop1": 0, "khop2": 0, "thieu": 0}
    for i, s in v.items():
        it = items.get(i); s = np.asarray(s, np.float32).copy()
        if it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc":
            c0 = s[:, 0].copy(); nc = c0.copy(); D = A1.dinh(c0); Ds = set(D.tolist())
            for t in D:
                k = key.get((i, int(t))); lech = 0
                for d in (1, -1, 2, -2):                                 # nen int8: dinh lech 1-2 khung so voi bang ung vien (fp) -> cua so lech <= 40 ms
                    if k is not None:
                        break
                    k = key.get((i, int(t) + d)); lech = abs(d)
                if k is None or not ok[k]:
                    n["thieu"] += 1; continue
                if c0[t] < g:                                            # G1: thanh vien khong chay, giu diem nen
                    n["cong_bo"] += 1; continue
                n["khop1" if lech == 1 else "khop2" if lech == 2 else "thay"] += 1
                lt = A1._lg(np.array([c0[t]]))[0]                       # logit cua CHINH dinh nen (khi khop lech, khong dung lv cua ung vien)
                p = 1 / (1 + np.exp(-(lt + add[k]))); nc[t] = p
                for d in (-1, 1):
                    if 0 <= t + d < len(nc) and (t + d) not in Ds:
                        nc[t + d] = min(c0[t + d] * p / c0[t], p)
            s[:, 0] = nc
        out[i] = s
    p = C.save_oof(ra, out)
    print(f"gop {ra}: nen {nen}, thanh vien {'+'.join(mem)}, cong g {g}: {n} -> {p}")
    return n


def kiem() -> None:
    gop("vft4v", ["wh"], 0.0, "q06_kiem_A1_vft4v")
    a = pickle.load(open(os.path.join(C.OOF_DIR, "q06_kiem_A1_vft4v.pkl"), "rb")); b = pickle.load(open(os.path.join(C.OOF_DIR, "m01_nen_vi_vft4v.pkl"), "rb"))
    d = max(float(np.abs(a[i].astype(np.float32) - b[i].astype(np.float32)).max()) for i in b)
    print(f"kiem gop (g 0, wh) vs m01_nen_vi_vft4v: {len(a)}/{len(b)} tep, max |Δ| {d:.2e}")
    print("KIEM_GOP_DAT" if d <= 1e-3 and set(a) == set(b) else "KIEM_GOP_BAI")


def dlogit() -> None:
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb"))
    v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); w, q = nap_mem("wh"), nap_mem("whq"); ok = (pv > 2e-4) & ~np.isnan(w) & ~np.isnan(q) & tab["vi"]
    d = np.abs(he_so(tab, lv, ok, [q]) - he_so(tab, lv, ok, [w]))
    res = []
    for g in (0.0, 0.1):
        m = ok & (pv >= max(g, 2e-4))
        res.append((g, int(m.sum()), d[m].mean(), np.percentile(d[m], 99), d[m].max()))
        print(f"Δ logit gop |whq - wh| (vi, nen vft4v, p nen >= {g}): n {m.sum()}, TB {d[m].mean():.3f}, p99 {np.percentile(d[m], 99):.3f}, max {d[m].max():.3f}")
    ok2 = res[1][3] <= 0.5 and res[1][4] <= 1.0
    print(f"DIEU_KIEN_G2 {'DAT' if ok2 else 'BAI'} (dat truoc: p99 <= 0,5 va max <= 1,0 tren ung vien p nen >= 0,1)")


def tile(nen: str, g: float) -> None:
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat()
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
    r, rg, real = [], [], []
    for i, s in v.items():
        it = items.get(i)
        if it is None or it["meta"].get("lang") != "vi" or it["set"] not in C.NAT or it["cfg"] != "goc":
            continue
        c0 = np.asarray(s[:, 0], np.float32); D = A1.dinh(c0); dur = len(c0) * C.DT
        r.append(len(D) / dur); rg.append(int((c0[D] >= g).sum()) / dur); real.append(bool(it.get("real")) and it["meta"].get("source") != "vss")
    r, rg, real = map(np.array, (r, rg, real))
    print(f"TILE {nen} g {g}: {len(r)} tep vi goc; ung vien/s TB {r.mean():.3f} -> {rg.mean():.3f} (p90 {np.percentile(r, 90):.3f} -> {np.percentile(rg, 90):.3f}); "
          f"tep that khong VSS {real.sum()}: {r[real].mean():.3f} -> {rg[real].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["whq", "gop", "kiem", "dlogit", "tile"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--nen", default="vft4v")
    ap.add_argument("--mem", nargs="+", default=["wh"])
    ap.add_argument("--g", type=float, default=0.0)
    ap.add_argument("--ra", default="")
    a = ap.parse_args()
    {"whq": lambda: whq(a.fold), "gop": lambda: gop(a.nen, a.mem, a.g, a.ra), "kiem": kiem, "dlogit": dlogit, "tile": lambda: tile(a.nen, a.g)}[a.buoc]()
