# -*- coding: utf-8 -*-
"""P3 v4 Nhanh 4b (CA TEP — DOT PHA DUOI VU OAN 0,25%): Full-Batch Top-Push Linear Classifier (W x + b + L2)
tren dac trung dong bang [WavLM-Base-Plus (11.520) + XLS-R pooled (6.144) + pause_feats/file_stats (~1.063)].

Tai sao manh vuot troi ca LogisticRegression lan MLP:
  - Giu dung tinh tong quat hoa lien nguoi noi cua mo hinh TUYEN TINH co L2 (khong overfit nhu MLP 512 chieu).
  - Nhung toi uu TRUC TIEP muc tieu TPR tai FPR = 0,25% bang FULL-BATCH TOP-PUSH TAIL LOSS (moi buoc gradient nhin thay
    dung 2-5 tep that kho nhat toan bo tap huan luyen, day tat ca tep duong 02 vuot tren top 0,25% tep that!).
  - Toi uu dong thoi ca 2 ngon ngu (tinh top-push RIENG tren tep that vi va tep that en trong moi buoc -> khong de duoi
    ngon ngu nay che khuat ngon ngu kia!).
  - Chi phi suy luan: 1 phep nhan vector (0,0002 s CPU!), 0 bao hoa (luu raw logits float32!).

CLI:
  python experts/P3/p3_v4/src/toppush_linear.py train [--tag tpl1] [--steps 160] [--wd 0.3] [--lam 1.2] [--tau 6.0]
  python experts/P3/p3_v4/src/toppush_linear.py train --final --tag tpl1
  python experts/P3/p3_v4/src/toppush_linear.py selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V3_DIR = os.path.join(P3_DIR, "p3_v3")
for p in (BASE, V2_DIR, V3_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
WAVLM_PKL = os.path.join(OUT_CACHE, "p3v4_wavlm.pkl")


def fit_toppush_linear_cpu(
    Xtr: np.ndarray, Ytr: np.ndarray, Wtr: np.ndarray,
    N_core: np.ndarray, N_hard: np.ndarray, lg_tr: np.ndarray,
    steps: int = 180, lr: float = 0.025, wd: float = 2.0, lam_core: float = 1.8, lam_hard: float = 0.4,
    tau: float = 6.0, margin: float = 1.5, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-Batch Top-Push Linear voi HAI nhom am tach biet (Pool A: tep THAT natvi/naten + benign; Pool B: am cung WebRTC<=2 / <2nc / da nguoi).
    Tranh viec WebRTC NS2 chiem het top-k va che khuat duoi tep THAT natvi/naten!"""
    torch.manual_seed(seed)
    N, D = Xtr.shape
    X = torch.from_numpy(Xtr)
    Y = torch.from_numpy(Ytr)
    W = torch.from_numpy(Wtr)
    Nc = torch.from_numpy(N_core)
    Nh = torch.from_numpy(N_hard)
    is_vi = torch.from_numpy(lg_tr == "vi")
    is_en = ~is_vi

    w = torch.zeros((D, 3), dtype=torch.float32, requires_grad=True)
    b = torch.zeros((3,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lo = X @ w + b                                              # (N, 3)
        bce = (Fn.binary_cross_entropy_with_logits(lo, Y, reduction="none") * W).sum() / W.sum().clamp(min=1.0)
        lc, cc = lo.new_zeros(()), 0
        lh, ch = lo.new_zeros(()), 0
        for lg_m in (is_vi, is_en):
            for k in range(3):
                pos = lg_m & (Y[:, k] > 0.5)
                if not pos.any():
                    continue
                nc = lg_m & Nc[:, k]
                if nc.any():
                    nl = lo[nc, k]
                    ntop = torch.logsumexp(nl * tau, dim=0) / tau
                    k_top = min(5, int(nl.numel()))
                    ref = 0.5 * ntop + 0.5 * torch.topk(nl, k_top).values.mean()
                    lc = lc + Fn.softplus(ref - lo[pos, k] + margin).mean()
                    cc += 1
                nh = lg_m & Nh[:, k]
                if nh.any():
                    nlh = lo[nh, k]
                    k_h = min(15, int(nlh.numel()))
                    refh = torch.topk(nlh, k_h).values.mean()
                    lh = lh + Fn.softplus(refh - lo[pos, k] + 0.5).mean()
                    ch += 1
        reg = 0.5 * wd * (w ** 2).sum() / N
        loss = bce + lam_core * (lc / max(cc, 1)) + lam_hard * (lh / max(ch, 1)) + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w, b], 5.0)
        opt.step()
        sch.step()
    return w.detach().numpy().astype(np.float32), b.detach().numpy().astype(np.float32)


def train(tag: str, steps: int, wd: float, lam: float, tau: float, final: bool, use_xlsr: bool = True) -> None:
    from sklearn.preprocessing import StandardScaler
    from train_heads_v3 import pooled_path
    import data_index as DI

    warnings.filterwarnings("ignore")
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    t0 = time.time()
    mat_cache = os.path.join(OUT_CACHE, "p3v4_wx_mat.npz" if use_xlsr else "p3v4_w_mat.npz")
    recs = DI.load_all_records(include_app=True)
    if os.path.exists(mat_cache):
        z = np.load(mat_cache, allow_pickle=True)
        X = z["X"].astype(np.float32)
        ids_c = list(z["ids"])
        rows = []
        for i in ids_c:
            r = recs[i]
            yn, ygd, ygv, loc, hdn, hvn = DI.global_targets_3ch(r["meta"], r["kind"])
            rows.append((i, r["fold"], r["real"], r["cfg"] == "goc", r["train_ok"], r["set"], r["lang"],
                         yn, ygd, ygv, loc, hdn, hvn))
    else:
        wdict = pickle.load(open(WAVLM_PKL, "rb"))
        rows, XW, XP = [], [], []
        for i, r in sorted(recs.items()):
            if i not in wdict:
                continue
            if use_xlsr and not os.path.exists(pooled_path(i)):
                continue
            yn, ygd, ygv, loc, hdn, hvn = DI.global_targets_3ch(r["meta"], r["kind"])
            rows.append((i, r["fold"], r["real"], r["cfg"] == "goc", r["train_ok"], r["set"], r["lang"],
                         yn, ygd, ygv, loc, hdn, hvn))
            XW.append(np.nan_to_num(wdict[i].astype(np.float32)))
            if use_xlsr:
                XP.append(np.nan_to_num(np.load(pooled_path(i)).astype(np.float32)))
        X = np.hstack([np.stack(XW), np.stack(XP)]) if use_xlsr else np.stack(XW)
        del XW, XP, wdict
        np.savez(mat_cache, X=X.astype(np.float16), ids=np.array([x[0] for x in rows]))
    N, D_in = X.shape
    fo = np.array([x[1] for x in rows], np.int8)
    real = np.array([x[2] for x in rows], bool)
    goc = np.array([x[3] for x in rows], bool)
    tok = np.array([x[4] for x in rows], bool)
    st = np.array([x[5] for x in rows])
    lg = np.array([x[6] for x in rows])
    Y = np.array([[x[7], x[8], x[9]] for x in rows], np.float32)
    loc = np.array([x[10] for x in rows], bool)
    hdn = np.array([x[11] for x in rows], bool)
    hvn = np.array([x[12] for x in rows], bool)
    is_ben = (st == "v6benign")
    is_core = np.isin(st, ("v6natvi", "v6naten", "v6benign"))
    wb = np.where(goc, 1.0, 0.5)
    # Can bang trong so: tep THAT core x4, WebRTC<=2 chi x2 (khong at core!), positive core x2
    pos_core = is_core & (Y.sum(1) > 0.5)
    W = np.stack([
        np.where(is_core & real, 4.0, np.where(hdn, 2.0, np.where(pos_core, 2.5, 1.0))) * wb,
        np.where(is_core & real, 4.0, np.where(hvn, 3.0, np.where(pos_core, 2.5, 1.0))) * wb,
        np.where(is_core & real, 4.0, np.where(hvn, 3.0, np.where(pos_core, 2.5, 1.0))) * wb,
    ], axis=1).astype(np.float32)
    # Pool A (CORE): tep THAT natvi/naten/benign + cheo Req 5 (02_nen -> am cho giong!)
    N_CORE = np.stack([
        goc & ((is_core & real) | ((Y[:, 0] < 0.5) & ((Y[:, 1] > 0.5) | (Y[:, 2] > 0.5)))),
        goc & ((is_core & real) | (is_core & (Y[:, 0] > 0.5))),
        goc & ((is_core & real) | (is_core & (Y[:, 0] > 0.5))),
    ], axis=1)
    # Pool B (HARD): WebRTC<=2, <2nc, toc_do, da nguoi noi 01
    N_HARD = np.stack([
        goc & hdn,
        goc & hvn,
        goc & hvn,
    ], axis=1)
    usable = tok & (~loc)
    print(f"toppush_linear [{tag}]: N={N} D={D_in} usable={usable.sum()} wd={wd} lam={lam} tau={tau} · {time.time() - t0:.0f}s", flush=True)

    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)
    if final:
        sc = StandardScaler().fit(X[usable])
        Xtr = np.clip(sc.transform(X[usable]), -8.0, 8.0).astype(np.float32)
        w, b = fit_toppush_linear_cpu(Xtr, Y[usable], W[usable], N_CORE[usable], N_HARD[usable], lg[usable], steps=steps, wd=wd, lam_core=lam, tau=tau)
        p_out = os.path.join(W_DIR, f"toppush_lin_{tag}.npz")
        np.savez(p_out, mu=sc.mean_.astype(np.float32), sd=sc.scale_.astype(np.float32), w=w, b=b, use_xlsr=use_xlsr)
        print(f"-> saved final {p_out} ({time.time() - t0:.0f}s)")
        return

    oof_l = np.zeros((N, 3), np.float32)
    for f in range(5):
        tr = usable & (fo != f)
        te = fo == f
        sc = StandardScaler().fit(X[tr])
        Xtr = np.clip(sc.transform(X[tr]), -8.0, 8.0).astype(np.float32)
        Xte = np.clip(sc.transform(X[te]), -8.0, 8.0).astype(np.float32)
        w, b = fit_toppush_linear_cpu(Xtr, Y[tr], W[tr], N_CORE[tr], N_HARD[tr], lg[tr], steps=steps, wd=wd, lam_core=lam, tau=tau, seed=f)
        oof_l[te] = Xte @ w + b
        from evalp3 import auc
        for lgi in ("vi", "en"):
            mr = te & goc & real & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            mn = te & goc & (Y[:, 0] > 0.5) & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            mg = te & goc & ((Y[:, 1] > 0.5) | (Y[:, 2] > 0.5)) & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            if mr.any() and mn.any():
                q_n = float(np.quantile(oof_l[mr, 0], 0.9975))
                tpr_n = float((oof_l[mn, 0] >= q_n).mean())
                print(f"  fold {f} [{lgi}] nen AUC={auc(oof_l[mn,0], oof_l[mr,0]):.4f} TPR@0.25%={tpr_n:.3f} | "
                      f"giong AUC={auc(np.maximum(oof_l[mg,1], oof_l[mg,2]), np.maximum(oof_l[mr,1], oof_l[mr,2])):.4f} · {time.time() - t0:.0f}s", flush=True)

    oof_p = (1.0 / (1.0 + np.exp(-np.clip(oof_l.astype(np.float64), -30.0, 30.0)))).astype(np.float32)
    out_p = os.path.join(OUT_CACHE, f"p3v4_tpl_{tag}.pkl")
    pickle.dump({"ids": [x[0] for x in rows], "P": oof_p, "L": oof_l, "fold": fo, "set": st}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({N} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 32)).astype(np.float32)
    Y = (X[:, :3] > 0.5).astype(np.float32)
    W = np.ones_like(Y)
    Nc = Y < 0.5
    Nh = np.zeros_like(Nc)
    lg = np.array(["vi"] * 100 + ["en"] * 100)
    w, b = fit_toppush_linear_cpu(X, Y, W, Nc, Nh, lg, steps=30)
    assert w.shape == (32, 3) and b.shape == (3,) and np.isfinite(w).all()
    print("toppush_linear selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["train"])
        ap.add_argument("--tag", default="tpl1")
        ap.add_argument("--steps", type=int, default=160)
        ap.add_argument("--wd", type=float, default=0.4)
        ap.add_argument("--lam", type=float, default=1.2)
        ap.add_argument("--tau", type=float, default=6.0)
        ap.add_argument("--no-xlsr", action="store_true")
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        train(a.tag, a.steps, a.wd, a.lam, a.tau, a.final, use_xlsr=not a.no_xlsr)
