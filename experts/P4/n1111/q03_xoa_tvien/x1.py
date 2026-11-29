# -*- coding: utf-8 -*-
"""q03 X1 (lanes/P4/nghien_cuu_1111b/q03_xoa_tvien.md §4–§5): Zipformer-vi (khuon m01 a2z.py, goi lai khong sua) tinh chinh DA NHIEM
2 dau (ghep, XOA) tren hop ung vien cot 0 (bang m01 ung.pkl + fb.npy) va cot 1 (bang X0 ung.pkl); OOF 5 fold theo nguoi noi.
Dung DAU XOA lam thanh vien kenh xoa, gop muon lam 0,5 dat truoc: vi z = z(X1); en z = (z(A1) + z(X1)) / 2 (A1 = whisper muon, nhu X0).
  fb       : fbank 2 s + nhan (y ghep, yx xoa) cho bang X0 -> cache/x1/{fb_x.npy, kz_x.npy, lab_x.npz}
  hoc      : --fold f [--steps N] [--tag T] -> cache/x1/pred{T}_f{f}.npy (chi so bang X0, logit xoa, logit ghep) + m{T}_f{f}.pt
  cong     : chi bao (fold 0, vi): AUC dau xoa / AUC dai cao / corr voi s, so voi A2Z muon (X0) tren cung ung vien
  gop      : experts/P4/oof/q03x1_<nen>.pkl = m01_nen_vi_<nen> voi cot 1 thay o dinh (cung cong thuc x0.gop)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402  (goi lai, khong sua)
from experts.P4.n1111.q03_xoa_tvien import x0 as X0  # noqa: E402

CX = X0.CD                                                    # bang X0: ung.pkl, pred.npz (A1 muon cho en)
CD = os.environ.get("Q03X1_CD", os.path.join(CX, "x1"))
CM = AZ.CD1                                                   # bang m01: ung.pkl; fbank m01 o AZ.CD/fb.npy


def fb(a) -> None:
    os.makedirs(CD, exist_ok=True); t0 = time.time()
    tab = pickle.load(open(os.path.join(CX, "ung.pkl"), "rb")); items = C.items_nat()
    n = len(tab["id"]); out = np.zeros((n, 200, 80), np.float16); kz = np.zeros(n, np.int64); y = np.zeros(n, np.int8); yx = np.zeros(n, np.int8)
    for i in dict.fromkeys(tab["id"].tolist()):
        r = np.where(tab["id"] == i)[0]; x = AZ.A1.doc_wav(tab["wav"][i])
        W, st, kk = AZ.cua_so(len(x), tab["t"][r])
        F = AZ.fbank([x[s:s + W] for s in st]); out[r, :F.shape[1]] = F[:, :200]; kz[r] = AZ.k_ra(kk)
        g, xo = C.joints2(items[i]["meta"])
        for k, t in zip(r, tab["t"][r]):
            y[k] = any(abs(t * C.DT - j) <= C.TOL for j in g); yx[k] = any(abs(t * C.DT - j) <= C.TOL for j in xo)
    np.save(os.path.join(CD, "fb_x.npy"), out); np.save(os.path.join(CD, "kz_x.npy"), kz); np.savez(os.path.join(CD, "lab_x.npz"), y=y, yx=yx)
    print(f"fb: {n} cua so bang X0 (xoa duong {yx.sum()}, ghep duong {y.sum()}), {time.time() - t0:.0f}s", flush=True)


def du_lieu():
    tm = pickle.load(open(os.path.join(CM, "ung.pkl"), "rb")); tx = pickle.load(open(os.path.join(CX, "ung.pkl"), "rb"))
    lab = np.load(os.path.join(CD, "lab_x.npz"))
    Fm = np.load(os.path.join(AZ.CD, "fb.npy"), mmap_mode="r"); Fx = np.load(os.path.join(CD, "fb_x.npy"), mmap_mode="r")
    km = np.load(os.path.join(AZ.CD, "kz.npy")); kx = np.load(os.path.join(CD, "kz_x.npy"))
    nm = len(tm["id"])
    Y = np.stack([np.r_[tm["y"], lab["y"]], np.r_[tm["yx"], lab["yx"]]], 1).astype(np.float32)
    fold = np.r_[tm["fold"], tx["fold"]]; K = np.r_[km, kx]
    get = lambda b: np.concatenate([Fm[b[b < nm]], Fx[b[b >= nm] - nm]]).astype(np.float32)  # noqa: E731  (b da sap xep)
    return tx, nm, Y, fold, K, get


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    tx, nm, Y, fold, K, get = du_lieu()
    tr = np.where(fold != a.fold)[0]; te = nm + np.where(tx["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AZ.mo_hinh(dev)
    m.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2)).to(dev)   # 2 dau: ghep, xoa
    enc = [p for n, p in m.named_parameters() if not n.startswith("h.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Y); Kt = torch.from_numpy(K); rng = np.random.default_rng(a.seed)
    m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(get(b)).to(dev), Kt[b].to(dev)), Yt[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss TB 200 buoc {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros((len(te), 2), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]; out[s:s + 128] = m(torch.from_numpy(get(b)).to(dev), Kt[b].to(dev)).cpu().numpy()
    np.save(os.path.join(CD, f"pred{a.tag}_f{a.fold}.npy"), np.c_[te - nm, out[:, 1], out[:, 0]].astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, f"m{a.tag}_f{a.fold}.pt"))
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    from sklearn.metrics import roc_auc_score
    yy = Y[te, 1]; vi = tx["vi"][te - nm]
    au = lambda m_: roc_auc_score(yy[m_], out[m_, 1]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold}: hoc {len(tr)}, du doan {len(te)} (bang X0); AUC dau xoa vi {au(vi):.3f}, en {au(~vi):.3f}; {(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB", flush=True)


def nap_pred(tag: str = "", folds=range(5)) -> np.ndarray:
    tx = pickle.load(open(os.path.join(CX, "ung.pkl"), "rb")); p = np.full(len(tx["id"]), np.nan)
    for f in folds:
        fn = os.path.join(CD, f"pred{tag}_f{f}.npy")
        if os.path.exists(fn):
            x = np.load(fn); p[x[:, 0].astype(int)] = x[:, 1]
    return p


def cong(a) -> None:
    """CHI BAO (Long: chay het, khong chan): fold 0 vi, nen vft4v; duong = cach moc xoa <= 0,1 s, am = ung vien tep that khong VSS."""
    from sklearn.metrics import roc_auc_score
    tx = pickle.load(open(os.path.join(CX, "ung.pkl"), "rb")); lab = np.load(os.path.join(CD, "lab_x.npz")); new = nap_pred(a.tag, [0])
    az = np.load(os.path.join(CX, "pred.npz"))["a2z"]; v = pickle.load(open(os.path.join(C.OOF_DIR, "m01_nen_vi_vft4v.pkl"), "rb"))
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tx["id"], tx["t"])])
    for vi in (True, False):
        m = (tx["fold"] == 0) & (tx["vi"] == vi) & (pv >= X0.SAN) & ((lab["yx"] == 1) | (tx["real"] & ~(tx["vss"] & vi))) & ~np.isnan(new)
        y = lab["yx"][m]; s = X0.lg(pv[m]); hi = s >= np.quantile(s[y == 0], 0.8)
        r = lambda q: (roc_auc_score(y, q), roc_auc_score(y[hi], q[hi]), np.corrcoef(q, s)[0, 1])  # noqa: E731
        x1, a2, s0 = r(new[m]), r(az[m]), r(s)
        print(f"| fold 0 {'vi' if vi else 'en'} (nền vft4v) | n {m.sum()} (+{y.sum()}) | X1 dau xoa: AUC {x1[0]:.3f} · dai cao {x1[1]:.3f} · corr {x1[2]:.2f} | "
              f"A2Z muon (X0): {a2[0]:.3f} · {a2[1]:.3f} · {a2[2]:.2f} | s: {s0[0]:.3f} · {s0[1]:.3f} | dat truoc (vi): AUC ≥ 0,87 · dai cao ≥ 0,85 · corr ≤ 0,55 |")


def gop(a) -> None:
    tab = pickle.load(open(os.path.join(CX, "ung.pkl"), "rb")); a1 = np.load(os.path.join(CX, "pred.npz"))["a1"]; x1 = nap_pred(a.tag)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    V = X0.nap_nen()
    for nen in a.nen:
        v = V[nen]
        pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = X0.lg(pv); that = tab["real"] & (pv >= X0.SAN); Z = np.full(len(pv), np.nan)
        for vi in (True, False):
            L = tab["vi"] == vi; ref = that & L & ~(tab["vss"] & vi)
            zx = X0.z_theo_fold(x1, lv, ref, tab["fold"])
            Z[L] = zx[L] if vi else (0.5 * (X0.z_theo_fold(a1, lv, ref, tab["fold"]) + zx))[L]
        out, nthay, thieu = {}, 0, 0
        for i, s in v.items():
            s = np.asarray(s, np.float32).copy()
            if i in tab["wav"]:
                c0 = s[:, 1].copy(); nc = c0.copy(); D = X0.dinh(c0); Ds = set(D.tolist())
                for t in D:
                    k = key.get((i, int(t)))
                    if k is None or np.isnan(Z[k]):
                        thieu += 1; continue
                    p = 1 / (1 + np.exp(-(lv[k] + X0.LAM * Z[k]))); nthay += 1; nc[t] = p
                    for d in (-1, 1):
                        if 0 <= t + d < len(nc) and (t + d) not in Ds:
                            nc[t + d] = min(c0[t + d] * p / c0[t], p)
                s[:, 1] = nc
            out[i] = s
        print(f"gop {nen}: thay {nthay} dinh cot xoa, thieu {thieu} -> {C.save_oof(f'q03x1{a.tag}_{nen}', out)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--nen", nargs="*", default=list(X0.NENS))
    a = ap.parse_args()
    {"fb": fb, "hoc": hoc, "cong": cong, "gop": gop}[a.cmd](a)


if __name__ == "__main__":
    main()
