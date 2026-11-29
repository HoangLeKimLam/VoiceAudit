# -*- coding: utf-8 -*-
"""q03 X0 (lanes/P4/nghien_cuu_1111b/q03_xoa_tvien.md §5): MUON thanh vien ghep cua m01 (A1 whisper, A2Z Zipformer; da hoc, KHONG hoc lai)
lam thanh vien KENH XOA, gop muon ngoai HGB, lam = 0,5 dat truoc. vi: z = z(A2Z); en: z = (z(A1) + z(A2Z)) / 2.
  ung  : ung vien = dinh cot 1 >= 0,02 cua 3 nen STACK (m01_nen_vi_vft4v / s1 / s2), natvi + naten goc -> cache/ung.pkl
  suy  : suy luan OOF (mo hinh fold k cham tep fold k; vi chi A2Z, en A1 + A2Z) -> cache/pred.npz
  gop  : experts/P4/oof/q03x0_<nen>.pkl = m01_nen_vi_<nen> voi cot 1 thay o dinh (z theo fold, hang so tren ung vien tep that fold khac)
  selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ  # noqa: E402  (chi dung, khong sua)

CD = os.environ.get("Q03_CD", os.path.join(C.P4, "cache", "n1111_q03_xoa_tvien"))
NENS = ("vft4v", "vft4vs1", "vft4vs2")
SAN, LAM = 0.02, 0.5


def dinh(c: np.ndarray, san: float = SAN) -> np.ndarray:
    c = np.asarray(c, np.float32); l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where((c >= san) & (c >= l) & (c >= r))[0]


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def nap_nen() -> dict:
    return {n: pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{n}.pkl"), "rb")) for n in NENS}


def ung(a) -> None:
    os.makedirs(CD, exist_ok=True); t0 = time.time()
    items = C.items_nat(); V = nap_nen()
    R = {k: [] for k in ("id", "t", "fold", "vi", "real", "vss")}
    for i, it in sorted(items.items()):
        if not (it["set"] in C.NAT and it["cfg"] == "goc" and it.get("wav") and it["meta"].get("lang") in ("vi", "en") and all(i in v for v in V.values())):
            continue
        T = min(len(v[i]) for v in V.values())
        for t in np.unique(np.concatenate([dinh(v[i][:T, 1]) for v in V.values()])):
            R["id"].append(i); R["t"].append(int(t)); R["fold"].append(int(it["fold"])); R["vi"].append(it["meta"]["lang"] == "vi")
            R["real"].append(bool(it["real"])); R["vss"].append(it["meta"].get("source") == "vss")
        if a.lim and len(set(R["id"])) >= a.lim:
            break
    tab = {k: np.array(v) for k, v in R.items()}; tab["wav"] = {i: items[i]["wav"] for i in set(R["id"])}
    pickle.dump(tab, open(os.path.join(CD, "ung.pkl"), "wb"))
    print(f"ung: {len(tab['wav'])} tep, {len(tab['id'])} ung vien (vi {tab['vi'].sum()}), {time.time() - t0:.0f}s", flush=True)


def suy(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); n = len(tab["id"])
    p1, p2 = np.full(n, np.nan), np.full(n, np.nan); F = A1.fe(); t0 = time.time()
    for f in range(5):
        m1 = A1.mo_hinh(dev); m1.load_state_dict(torch.load(os.path.join(A1.CD, f"m_f{f}.pt"), map_location=dev)); m1.eval()
        mz = AZ.mo_hinh(dev, nap=False); mz.load_state_dict(torch.load(os.path.join(AZ.CD, f"m_f{f}.pt"), map_location=dev, weights_only=True)); mz.eval()
        idx = np.where(tab["fold"] == f)[0]; ids = list(dict.fromkeys(tab["id"][idx].tolist()))
        for i in ids:
            r = idx[tab["id"][idx] == i]; ts = tab["t"][r]; x = A1.doc_wav(tab["wav"][i])
            with torch.no_grad():
                Wz, sz, kz = AZ.cua_so(len(x), ts)
                if Wz == AZ.L:
                    p2[r] = mz(torch.from_numpy(AZ.fbank([x[s:s + Wz] for s in sz]).astype(np.float32)).to(dev), torch.from_numpy(AZ.k_ra(kz)).to(dev)).cpu().numpy()
                if not tab["vi"][r[0]]:
                    W, st, kk = A1.cua_so(len(x), ts)
                    if W == A1.L:
                        p1[r] = m1(torch.from_numpy(A1.mel(F, [x[s:s + W] for s in st]).astype(np.float32)).to(dev), torch.from_numpy(kk).to(dev)).cpu().numpy()
        print(f"fold {f}: {len(ids)} tep, {len(idx)} ung vien; {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(CD, "pred.npz"), a1=p1, a2z=p2)
    print(f"suy: thieu A2Z {np.isnan(p2).sum()}, thieu A1 (en) {np.isnan(p1[~tab['vi']]).sum()}")


def z_theo_fold(m, lv, ref, fold) -> np.ndarray:
    """z = k (m - trung vi), k = (p99 - tv)_s / (p99 - tv)_m, hang so tren ung vien `ref` cua fold khac (ham thuan)."""
    z = np.full(len(m), np.nan)
    for f in range(5):
        r = ref & (fold != f) & ~np.isnan(m)
        if r.sum() < 20:
            continue
        k = (np.percentile(lv[r], 99) - np.median(lv[r])) / (np.percentile(m[r], 99) - np.median(m[r]))
        te = fold == f; z[te] = k * (m[te] - np.median(m[r]))
    return z


def gop(a) -> None:
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); P = np.load(os.path.join(CD, "pred.npz"))
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    V = nap_nen()
    for nen in a.nen:
        v = V[nen]
        pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = lg(pv); co = pv >= SAN                                         # dinh cua CHINH nen nay (bang la hop 3 seed)
        that = tab["real"] & co
        Z = np.full(len(pv), np.nan)
        for vi in (True, False):
            L = tab["vi"] == vi; ref = that & L & ~(tab["vss"] & vi)
            z2 = z_theo_fold(P["a2z"], lv, ref, tab["fold"])
            if vi:
                Z[L] = z2[L]
            else:
                z1 = z_theo_fold(P["a1"], lv, ref, tab["fold"]); Z[L] = (0.5 * (z1 + z2))[L]
        out, nthay, thieu = {}, 0, 0
        for i, s in v.items():
            s = np.asarray(s, np.float32).copy()
            if i in tab["wav"]:
                c0 = s[:, 1].copy(); nc = c0.copy(); D = dinh(c0); Ds = set(D.tolist())
                for t in D:
                    k = key.get((i, int(t)))
                    if k is None or np.isnan(Z[k]):
                        thieu += 1; continue
                    p = 1 / (1 + np.exp(-(lv[k] + LAM * Z[k]))); nthay += 1; nc[t] = p
                    for d in (-1, 1):
                        if 0 <= t + d < len(nc) and (t + d) not in Ds:
                            nc[t + d] = min(c0[t + d] * p / c0[t], p)
                s[:, 1] = nc
            out[i] = s
        p = C.save_oof(f"q03x0_{nen}", out)
        print(f"gop {nen}: thay {nthay} dinh cot xoa, thieu {thieu} -> {p}", flush=True)


def selftest() -> None:
    c = np.full(30, 1e-3, np.float32); c[5] = 0.5; c[4] = c[6] = 0.3; c[20] = 0.01
    assert dinh(c).tolist() == [5]
    rng = np.random.default_rng(0); m = rng.normal(size=500); lv = 2 * m + 1; fold = np.arange(500) % 5
    z = z_theo_fold(m, lv, np.ones(500, bool), fold)
    assert np.allclose(z, 2 * (m - np.median(m)), atol=0.3), "z phai xap xi 2 (m - tv)"
    print("x0 selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--nen", nargs="*", default=list(NENS))
    a = ap.parse_args()
    {"ung": ung, "suy": suy, "gop": gop, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
