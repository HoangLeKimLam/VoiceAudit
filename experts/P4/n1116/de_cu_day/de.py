# -*- coding: utf-8 -*-
"""de_cu_day buoc 3 (vong 1 dung truoc buoc nay; vong 2 dung voi X1 am day --tag _x1d): de cu moi = hop(ung vien dinh int8 H6, dinh luoi day S >= san), cham CHINH XAC (cua so can tam) bang A2Z + X1, ghep cot 1 nhu H6.
  de           -> cache/n1116_de_cu_day/ung_moi.pkl (chi dinh day KHONG trung ung vien cu +-2 khung; san theo fold = phan vi Q_SAN cua max S tep that fold khac)
  suy  (GPU)   -> cache/n1116_de_cu_day/pred_moi.npz (a2z, x1x, x1g logit)
  gop --ra R   -> oof/R_<s>.pkl: cot 0 = h32tr3_<s>, cot 1 = <base>_<s> + dinh moi (vi; en neu --en) p = sigmoid(logit(max(c0, SAN)) + LAM Z)
  x1suy (GPU)  -> $Q03X1_CD/pred_f{f}.npy: X1 trong $DCD_X1 cham bang ung vien H6 int8 cu (nhu x1c.suy), de chay lai h6i8.py voi X1 moi
Env: DCD_X1 (thu muc m_f*.pt cua X1), Q03X1_CD (du doan X1 tren ung vien cu; mac dinh n1113_h6i8/x1)."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
from scipy.signal import find_peaks

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
os.environ["Q03_CD"] = os.path.join(KHO, "experts", "P4", "cache", "n1113_h6i8")      # nhu job 13_h6i8: x1.CX gan luc import
os.environ.setdefault("Q03X1_CD", os.path.join(os.environ["Q03_CD"], "x1"))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1116.de_cu_day import chan as CH, day as DY  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402

Q_SAN, SAN, LAM = 0.90, 0.02, 1.0                       # dat truoc, khong chon tren fold cham
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
H6 = DY.H6


def de(a) -> None:
    G = DY.tep_goc(); R = CH.nap_luoi(a.tag); old = pickle.load(open(os.path.join(H6, "ung.pkl"), "rb"))
    cu = {}
    for i, t in zip(old["id"], old["t"]):
        cu.setdefault(i, []).append(int(t))
    T = {k: [] for k in ("id", "t", "fold", "vi", "real", "vss")}
    for lg in ("vi", "en"):
        S = CH.z_fold(R, G, [0, 1, 2], lg)
        mx = {i: float(s.max()) for i, s in S.items()}
        san = {f: np.quantile([mx[i] for i in S if G[i]["real"] and G[i]["fold"] != f], Q_SAN) for f in range(5)}
        n0 = 0
        for i, s in S.items():
            ts = R[i][0]; f = G[i]["fold"]
            for k in find_peaks(s.astype(np.float64), height=san[f], distance=int(np.ceil(C.D.MAXD / 2)))[0]:   # cach >= 0,3 s tren luoi 40 ms
                t = int(ts[k]); n0 += 1
                if any(abs(t - u) <= 2 for u in cu.get(i, ())):
                    continue
                T["id"].append(i); T["t"].append(t); T["fold"].append(f); T["vi"].append(lg == "vi")
                T["real"].append(bool(G[i]["real"])); T["vss"].append(G[i]["meta"].get("source") == "vss")
        print(f"de {lg}: san theo fold {[round(float(v), 3) for v in san.values()]}, {n0} dinh day, moi (khong trung cu) {sum(np.array(T['vi']) == (lg == 'vi'))}")
    tab = {k: np.array(v) for k, v in T.items()}; tab["wav"] = {i: G[i]["wav"] for i in set(T["id"])}
    pickle.dump(tab, open(os.path.join(DY.CD, f"ung_moi{a.tag}.pkl"), "wb"))


def suy(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab = pickle.load(open(os.path.join(DY.CD, f"ung_moi{a.tag}.pkl"), "rb")); out = np.full((len(tab["id"]), 3), np.nan); t0 = time.time()
    for f in range(5):
        A, X = DY.nap(f, dev); idx = np.where(tab["fold"] == f)[0]
        for i in dict.fromkeys(tab["id"][idx].tolist()):
            r = idx[tab["id"][idx] == i]; x = AZ.A1.doc_wav(tab["wav"][i]); W, st, kk = AZ.cua_so(len(x), tab["t"][r])
            if W != AZ.L:
                continue
            Ff = AZ.fbank([x])[0]                       # fbank cat tu ca tep == fbank tung cua so (kiem: |d| 0,002 logit)
            for s in range(0, len(r), DY.B):
                fb = np.stack([Ff[b // 160: b // 160 + 200] for b in st[s:s + DY.B]]).astype(np.float32)
                if fb.shape[1] < 200:
                    fb = np.pad(fb, ((0, 0), (0, 200 - fb.shape[1]), (0, 0)))
                with torch.no_grad():
                    xb = torch.from_numpy(fb).to(dev); k = torch.from_numpy(AZ.k_ra(kk[s:s + DY.B])).to(dev)
                    ha, hx = DY.head(A, DY.enc(A, xb), k)[:, 0], DY.head(X, DY.enc(X, xb), k)
                    out[r[s:s + DY.B]] = torch.stack([ha, hx[:, 1], hx[:, 0]], 1).cpu().numpy()
        vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
        print(f"suy fold {f}: {len(idx)} ung vien, {time.time() - t0:.0f}s, VRAM dinh {vram:.0f} MiB", flush=True)
        del A, X
    np.savez(os.path.join(DY.CD, f"pred_moi{a.tag}.npz"), a2z=out[:, 0], x1x=out[:, 1], x1g=out[:, 2])
    print(f"suy: thieu {np.isnan(out[:, 0]).sum()} / {len(out)}")


def gop(a) -> None:
    """H6 (h6i8.py) giu nguyen cho dinh cu; dinh moi: z moi thanh vien theo HANG SO CUA DINH CU (z_theo_fold tren ung vien cu tep that fold khac),
    p = sigmoid(logit(max(c0, SAN)) + LAM * TB z). Hang so tinh lai tu h6i8 de khong sua ma cu."""
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    from experts.P4.n1113.h6_i8 import h6i8 as H
    old = pickle.load(open(os.path.join(H6, "ung.pkl"), "rb"))
    assert X0.CD == H6 and H.X1.CX == H6 and H.X1.CD == os.environ["Q03X1_CD"]
    SRC = H.nguon(old)
    new = pickle.load(open(os.path.join(DY.CD, f"ung_moi{a.tag}.pkl"), "rb")); P = np.load(os.path.join(DY.CD, f"pred_moi{a.tag}.npz"))
    langs = (True, False) if a.en else (True,)
    for s in SEEDS:
        base = pickle.load(open(os.path.join(C.OOF_DIR, f"{a.base}_{s}.pkl"), "rb"))
        gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32tr3_{s}.pkl"), "rb"))
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb"))
        pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(old["id"], old["t"])])
        lv = X0.lg(pv)
        add = np.full(len(new["id"]), np.nan)
        for vi in langs:
            ref = old["real"] & (pv >= X0.SAN) & (old["vi"] == vi) & ~(old["vss"] & vi)
            L = new["vi"] == vi; Z = []
            for nm in H.VI:
                m_o, m_n = SRC[nm], P[nm]; z = np.full(len(m_n), np.nan)
                for f in range(5):
                    r = ref & (old["fold"] != f) & ~np.isnan(m_o)
                    k = (np.percentile(lv[r], 99) - np.median(lv[r])) / (np.percentile(m_o[r], 99) - np.median(m_o[r]))
                    te = new["fold"] == f; z[te] = k * (m_n[te] - np.median(m_o[r]))
                Z.append(z)
            add[L] = (LAM * np.nanmean(Z, 0))[L]
        by = {}
        for k, i in enumerate(new["id"]):
            if not np.isnan(add[k]):
                by.setdefault(i, []).append(k)
        out, n = {}, dict(moi=0, vuot_cu=0)
        for i, d in base.items():
            Pq = np.asarray(d, np.float32)[:, :2].copy()
            if i in gh:
                g = np.asarray(gh[i], np.float32); m = min(len(Pq), len(g)); Pq[:m, 0] = g[:m, 0]
            if i in by:
                c0 = Pq[:, 1].copy(); nc = c0.copy()
                for k in by[i]:
                    t = int(new["t"][k])
                    if t >= len(nc):
                        continue
                    p = 1 / (1 + np.exp(-(X0.lg(np.array([max(c0[t], SAN)]))[0] + add[k]))); n["moi"] += 1
                    if p > nc[t]:                                                       # dinh p, 0,7 p hai ben (quy uoc a1.dinh)
                        n["vuot_cu"] += 1; nc[t] = p
                        for dd in (-1, 1):
                            if 0 <= t + dd < len(nc):
                                nc[t + dd] = max(nc[t + dd], 0.7 * p)
                Pq[:, 1] = nc
            out[i] = Pq
        print(f"{a.ra}_{s}: {n} ->", C.save_oof(f"{a.ra}_{s}", out), flush=True)


def gopq(a) -> None:
    """Cot = max(<base> cot 1, g_f(S luoi)) tai MOI dinh luoi S >= san (vi): g_f = anh xa phan vi max-tep-that cua S -> max-tep-that cua <base>
    (tep that vi khong VSS, fold != f) — hien thuc luat HOAC cua G2 bang mot cot, khong tham so chon."""
    G = DY.tep_goc(); R = CH.nap_luoi(a.tag); S = CH.z_fold(R, G, [0, 1, 2], "vi"); q = np.linspace(0, 1, 401)
    for s in SEEDS:
        base = pickle.load(open(os.path.join(C.OOF_DIR, f"{a.base}_{s}.pkl"), "rb"))
        gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32tr3_{s}.pkl"), "rb"))
        that = [i for i in S if i in base and G[i]["real"] and G[i]["meta"].get("source") != "vss"]
        mS = {i: float(S[i].max()) for i in that}; mH = {i: float(np.asarray(base[i], np.float32)[:, 1].max()) for i in that}
        g = {}
        for f in range(5):
            tr = [i for i in that if G[i]["fold"] != f]
            g[f] = (np.quantile([mS[i] for i in tr], q), np.quantile([mH[i] for i in tr], q), np.quantile([mS[i] for i in tr], Q_SAN))
        out, n = {}, dict(dinh=0, vuot=0)
        for i, d in base.items():
            P = np.asarray(d, np.float32)[:, :2].copy()
            if i in gh:
                h = np.asarray(gh[i], np.float32); m = min(len(P), len(h)); P[:m, 0] = h[:m, 0]
            if i in S:
                xs, ys, san = g[G[i]["fold"]]; ts = R[i][0]; nc = P[:, 1]
                for k in find_peaks(S[i].astype(np.float64), height=san, distance=int(np.ceil(C.D.MAXD / 2)))[0]:
                    t = int(ts[k]); n["dinh"] += 1
                    if t >= len(nc):
                        continue
                    p = float(np.interp(S[i][k], xs, ys))
                    if p > nc[t]:
                        n["vuot"] += 1; nc[t] = p
                        for dd in (-1, 1):
                            if 0 <= t + dd < len(nc):
                                nc[t + dd] = max(nc[t + dd], 0.7 * p)
            out[i] = P
        print(f"{a.ra}_{s}: {n} ->", C.save_oof(f"{a.ra}_{s}", out), flush=True)


def x1suy(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    tx = pickle.load(open(os.path.join(H6, "ung.pkl"), "rb")); od = os.environ["Q03X1_CD"]; os.makedirs(od, exist_ok=True)
    assert os.path.abspath(od) != os.path.abspath(os.path.join(H6, "x1")), "khong ghi de du doan X1 cu"
    F = np.load(os.path.join(H6, "x1", "fb_x.npy"), mmap_mode="r"); K = np.load(os.path.join(H6, "x1", "kz_x.npy"))
    for f in range(5):
        _, m = DY.nap(f, dev); te = np.where(tx["fold"] == f)[0]; out = np.zeros((len(te), 2), np.float32)
        with torch.no_grad():
            for s in range(0, len(te), 64):
                b = te[s:s + 64]; out[s:s + 64] = m(torch.from_numpy(np.asarray(F[b], np.float32)).to(dev), torch.from_numpy(K[b]).to(dev)).cpu().numpy()
        np.save(os.path.join(od, f"pred_f{f}.npy"), np.c_[te, out[:, 1], out[:, 0]].astype(np.float64))
        print(f"x1suy fold {f}: {len(te)} ung vien ({DY.X1D})", flush=True); del m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["de", "suy", "gop", "gopq", "x1suy"]); ap.add_argument("--ra", default="dcd")
    ap.add_argument("--en", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--base", default="h6i8f")
    a = ap.parse_args()
    {"de": de, "suy": suy, "gop": gop, "gopq": gopq, "x1suy": x1suy}[a.cmd](a)
