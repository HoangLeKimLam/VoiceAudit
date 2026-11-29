# -*- coding: utf-8 -*-
"""de_cu_day (lanes/P4/moi_1116/BAO_de_cu_day.md): cham LUOI DAY 40 ms bang thanh vien kenh xoa DA HOC (khong hoc lai, dung fold):
A2Z Zipformer (n1111_m01_nen_vi/a2z/m_f{k}.pt, 1 dau) va X1 hai dau (n1111_q03_xoa_tvien/x1/m_f{k}.pt: ghep, xoa).
Moi cua so 2 s (nhu a2z.cua_so) phuc vu 5 diem luoi (0,2 s); dau doc o 5 vi tri k (lech tam <= 80 ms). Fbank cat tu fbank ca tep.
  luoi [--lim N] [--folds ...]  -> cache/n1116_de_cu_day/luoi_f{k}.pkl {id: (ts khung 20 ms, out (n,3) float16 = a2z, x1x, x1g logit)}
  kiem                           -> so luoi voi duong chinh xac (cua so can tam, fbank tung cua so) va du doan da luu tai ung vien fold 0"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402  (chi goi, khong sua)

CD = os.path.join(C.P4, "cache", "n1116_de_cu_day")
X1D = os.environ.get("DCD_X1", os.path.join(C.P4, "cache", "n1111_q03_xoa_tvien", "x1"))   # X1 moi (am day): DCD_X1=<CD>/x1d
H6 = os.path.join(C.P4, "cache", "n1113_h6i8")
NB, B = 5, 64                                   # 5 diem luoi / cua so; lo 64 cua so


def nap(f: int, dev: str):
    import torch
    a = AZ.mo_hinh(dev, nap=False); a.load_state_dict(torch.load(os.path.join(AZ.CD, f"m_f{f}.pt"), map_location=dev, weights_only=True)); a.eval()
    x = AZ.mo_hinh(dev, nap=False)
    x.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)
    x.load_state_dict(torch.load(os.path.join(X1D, f"m_f{f}.pt"), map_location=dev, weights_only=True)); x.eval()
    return a, x


def enc(m, x):
    """chep M.forward cua a2z: phan encoder -> Z (B, T', 512) @ 40 ms."""
    import torch
    xl = torch.full((x.shape[0],), x.shape[1], dtype=torch.int64, device=x.device)
    x, xl = m.encoder_embed(x, xl)
    Z, _ = m.encoder(x.permute(1, 0, 2), xl, torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device))
    return Z.permute(1, 0, 2)


def head(m, Z, k):
    """chep M.forward cua a2z: phan dau tai khung k (B,) -> (B, n_dau)."""
    import torch
    k = k.clamp(4, Z.shape[1] - 5); ar = torch.arange(Z.shape[1], device=Z.device)[None]
    lm = ((ar >= k[:, None] - 3) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 3)).float()
    le = (Z * lm[..., None]).sum(1) / 3; ri = (Z * rm[..., None]).sum(1) / 3
    return m.h(torch.cat([le, ri, (le - ri).abs()], 1))


def cua_so_luoi(n: int):
    """luoi ts (khung 20 ms, buoc 2) cua tep n mau; moi khoi 5 diem dung cua so cua diem giua (ham thuan).
    -> ts, st (bat dau cua so moi khoi), kz (khung dau ra cho moi diem: (n_khoi, 5)), W"""
    T = n // AZ.HOP; ts = np.arange(0, T, 2); nk = -(-len(ts) // NB)
    tsp = np.r_[ts, np.full(nk * NB - len(ts), ts[-1])].reshape(nk, NB)
    W, st, _ = AZ.cua_so(n, tsp[:, NB // 2])
    kz = AZ.k_ra((tsp * AZ.HOP - st[:, None]) // AZ.HOP)
    return ts, st, kz, W


def cham_tep(x, A, X, dev):
    import torch
    ts, st, kz, W = cua_so_luoi(len(x))
    if W != AZ.L:
        return None
    Ff = AZ.fbank([x])[0]                                       # fbank ca tep (10 ms); cua so bat dau o boi so 320 mau = 2 khung
    out = np.zeros((len(st), NB, 3), np.float32)
    for s in range(0, len(st), B):
        fb = np.stack([Ff[a // 160: a // 160 + 200] for a in st[s:s + B]]).astype(np.float32)
        if fb.shape[1] < 200:                                   # duoi tep: fbank ca tep ngan hon 200 khung -> them 0
            fb = np.pad(fb, ((0, 0), (0, 200 - fb.shape[1]), (0, 0)))
        with torch.no_grad():
            xb = torch.from_numpy(fb).to(dev); Za, Zx = enc(A, xb), enc(X, xb)
            for j in range(NB):
                k = torch.from_numpy(kz[s:s + B, j]).to(dev)
                ha, hx = head(A, Za, k)[:, 0], head(X, Zx, k)
                out[s:s + B, j] = torch.stack([ha, hx[:, 1], hx[:, 0]], 1).cpu().numpy()
    return ts, out.reshape(-1, 3)[: len(ts)].astype(np.float16)


def tep_goc():
    it = C.items_nat()
    return {i: v for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en")}


def luoi(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs(CD, exist_ok=True)
    G = tep_goc(); t0 = time.time()
    for f in a.folds:
        A, X = nap(f, dev); ids = sorted(i for i, v in G.items() if v["fold"] == f)[: a.lim or None]; R, ngan = {}, 0
        for n, i in enumerate(ids):
            r = cham_tep(AZ.A1.doc_wav(G[i]["wav"]), A, X, dev)
            if r is None:
                ngan += 1; continue
            R[i] = r
            if n % 500 == 0:
                print(f"  fold {f}: {n}/{len(ids)} tep, {time.time() - t0:.0f}s", flush=True)
        fn = os.path.join(CD, f"luoi_f{f}{a.tag}.pkl"); pickle.dump(R, open(fn + ".tmp", "wb")); os.replace(fn + ".tmp", fn)
        vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
        print(f"luoi fold {f}: {len(R)} tep, bo {ngan} tep < 2 s, {sum(len(v[0]) for v in R.values())} diem, {time.time() - t0:.0f}s, VRAM dinh {vram:.0f} MiB -> {fn}", flush=True)
        del A, X; torch.cuda.empty_cache() if dev == "cuda" else None


def kiem(a) -> None:
    """fold 0, <= a.lim (300) ung vien t chan cua bang H6 int8, 4 duong cho a2z va x1x: da luu | chinh xac (cua so can tam, fbank tung cua so)
    | fbank cat tu ca tep, can tam | luoi (fbank cat, cua so cua khoi 5 diem, lech tam <= 80 ms)."""
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab = pickle.load(open(os.path.join(H6, "ung.pkl"), "rb")); PR = np.load(os.path.join(H6, "pred.npz"))
    px = np.full(len(tab["id"]), np.nan)
    for f in range(5):
        z = np.load(os.path.join(H6, "x1", f"pred_f{f}.npy")); px[z[:, 0].astype(int)] = z[:, 1]
    idx = [k for k in np.where(tab["fold"] == 0)[0] if tab["t"][k] % 2 == 0]
    idx = np.random.default_rng(0).permutation(idx)[: a.lim or 300]; A, X = nap(0, dev); rows = []
    for k in idx:
        x = AZ.A1.doc_wav(tab["wav"][tab["id"][k]]); t = int(tab["t"][k]); Ff = AZ.fbank([x])[0]; v = [PR["a2z"][k], px[k]]
        ts, stb, kzb, W = cua_so_luoi(len(x)); b = t // 2 // NB
        W, st, kk = AZ.cua_so(len(x), [t])
        cands = [AZ.fbank([x[st[0]:st[0] + W]]), Ff[None, st[0] // 160: st[0] // 160 + 200], Ff[None, stb[b] // 160: stb[b] // 160 + 200]]
        kks = [AZ.k_ra(kk), AZ.k_ra(kk), kzb[b, t // 2 % NB: t // 2 % NB + 1]]
        if W != AZ.L or any(c.shape[1] != 200 for c in cands):
            continue
        with torch.no_grad():
            for fb, kt in zip(cands, kks):
                fb = torch.from_numpy(np.asarray(fb, np.float32)).to(dev); kt = torch.from_numpy(np.asarray(kt, np.int64)).to(dev)
                v += [head(A, enc(A, fb), kt)[0, 0].item(), head(X, enc(X, fb), kt)[0, 1].item()]
        rows.append(v)
    r = np.array(rows, np.float64); r = r[~np.isnan(r).any(1)]
    for c, nm in ((0, "a2z"), (1, "x1x")):
        s, e, fc, g = r[:, c], r[:, 2 + c], r[:, 4 + c], r[:, 6 + c]
        print(f"kiem {nm} (n {len(r)}, sd {e.std():.3f}): |chinh xac - da luu| {np.abs(e - s).mean():.4f} | fbank cat: |d| {np.abs(fc - e).mean():.4f} corr {np.corrcoef(fc, e)[0, 1]:.4f}"
              f" | luoi: |d| {np.abs(g - e).mean():.4f} corr {np.corrcoef(g, e)[0, 1]:.4f}", flush=True)


def selftest() -> None:
    ts, st, kz, W = cua_so_luoi(10 * 16000)
    assert W == AZ.L and len(ts) == 250 and kz.shape == (50, 5)
    assert (np.diff(kz[10]) == 1).all() and kz[10, 2] == 24, kz[10]          # giua tep: diem giua o khung ra 24, 5 diem lien tiep 40 ms
    assert st[0] == 0 and st[-1] == 500 * 320 - AZ.L
    print("day selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(5))); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"luoi": luoi, "kiem": kiem, "selftest": lambda a: selftest()}[a.cmd](a)
