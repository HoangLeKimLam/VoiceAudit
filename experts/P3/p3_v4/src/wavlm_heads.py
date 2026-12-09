# -*- coding: utf-8 -*-
"""P3 v4 Nhanh 4 (CA TEP): Mo hinh dau ca tep tren `microsoft/wavlm-base-plus` (da huan luyen san cho khu on + nhieu nguoi noi)
ket hop voi vector gop XLS-R (6144) — hai ho mo hinh bo tro (MLP Top-Push Tail Loss + LogisticRegression), 5 fold theo NGUOI NOI.

Dau ra: .tmp_v6/cache/p3v4_wavlm_heads_<tag>.pkl {"ids", "MLP": (N, 3), "LR": (N, 3), "fold", "set"}
  3 cot: [nen, giong_dsp, giong_vc].
CLI:
  python experts/P3/p3_v4/src/wavlm_heads.py train [--tag w1] [--epochs 25]
  python experts/P3/p3_v4/src/wavlm_heads.py train --final --tag w1
  python experts/P3/p3_v4/src/wavlm_heads.py selftest"""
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

OUT_CACHE = os.path.join(BASE, ".tmp_v6", "cache")
WAVLM_PKL = os.path.join(OUT_CACHE, "p3v4_wavlm.pkl")


class ResMLP(nn.Module):
    def __init__(self, d_in: int, h: int = 512):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.35))
        self.b1 = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.35), nn.Linear(h, h))
        self.n1 = nn.LayerNorm(h)
        self.out = nn.Linear(h, 3)

    def forward(self, x):
        z = self.inp(x)
        z = self.n1(z + self.b1(z))
        return self.out(z)


def tail_loss(logits, y, w, neg, lam: float = 0.7, tau: float = 4.0, margin: float = 1.5):
    bce = (Fn.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    lt, c = logits.new_zeros(()), 0
    for k in range(3):
        pos = y[:, k] > 0.5
        nm = neg[:, k]
        if pos.any() and nm.any():
            ntop = torch.logsumexp(logits[nm, k] * tau, dim=0) / tau
            lt = lt + Fn.softplus(ntop - logits[pos, k] + margin).mean()
            c += 1
    return bce + lam * lt / max(c, 1)


def train(tag: str, epochs: int, use_xlsr: bool, final: bool, seed: int) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_heads_v3 import pooled_path
    import data_index as DI

    warnings.filterwarnings("ignore")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    wdict = pickle.load(open(WAVLM_PKL, "rb"))
    recs = DI.load_all_records(include_app=True)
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
    wb = np.where(goc, 1.0, 0.5)
    W = np.stack([
        np.where(real, 3.0, 1.0) * np.where(hdn, 4.0, np.where(is_ben, 2.5, 1.0)) * wb,
        np.where(real, 3.0, 1.0) * np.where(hvn, 5.0, np.where(is_ben, 2.5, 1.0)) * wb,
        np.where(real, 3.0, 1.0) * np.where(hvn, 4.0, np.where(is_ben, 2.5, 1.0)) * wb,
    ], axis=1).astype(np.float32)
    NEG = np.stack([
        real | hdn | is_ben | ((Y[:, 0] < 0.5) & ((Y[:, 1] > 0.5) | (Y[:, 2] > 0.5))),
        real | hvn | is_ben | (Y[:, 0] > 0.5),
        real | hvn | is_ben | (Y[:, 0] > 0.5),
    ], axis=1)
    usable = tok & (~loc)
    print(f"wavlm_heads: N={N} D={D_in} usable={usable.sum()} (use_xlsr={use_xlsr}) · {time.time() - t0:.0f}s", flush=True)

    oof_mlp = np.zeros((N, 3), np.float32)
    oof_lr = np.zeros((N, 3), np.float32)
    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)
    run_folds = [-1] if final else list(range(5))

    for f in run_folds:
        tr = usable if final else (usable & (fo != f))
        te = np.ones(N, bool) if final else (fo == f)
        sc = StandardScaler().fit(X[tr])
        Xtr = np.clip(sc.transform(X[tr]), -8, 8).astype(np.float32)
        Xte = np.clip(sc.transform(X[te]), -8, 8).astype(np.float32) if not final else None

        # 1) Regularized Logistic Regression (C=0.002 -> stable tails!)
        lr_W, lr_b = [], []
        for k in range(3):
            clf = LogisticRegression(C=0.002, max_iter=600).fit(Xtr, Y[tr, k].astype(int), sample_weight=W[tr, k])
            lr_W.append(clf.coef_[0].astype(np.float32))
            lr_b.append(float(clf.intercept_[0]))
            if not final:
                oof_lr[te, k] = clf.predict_proba(Xte)[:, 1]

        # 2) Residual MLP with Top-Push Tail Loss (GPU, ~10s/fold!)
        torch.manual_seed(seed * 10 + (f if f >= 0 else 9))
        rng = np.random.default_rng(seed * 10 + (f if f >= 0 else 9))
        net = ResMLP(D_in, h=512).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=3e-2)
        bs = 256
        steps = epochs * ((len(Xtr) + bs - 1) // bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=steps, pct_start=0.15)
        Xtr_t = torch.from_numpy(Xtr).to(dev)
        Ytr_t = torch.from_numpy(Y[tr]).to(dev)
        Wtr_t = torch.from_numpy(W[tr]).to(dev)
        Ntr_t = torch.from_numpy(NEG[tr]).to(dev)
        idx_all = np.arange(len(Xtr))
        for ep in range(epochs):
            net.train()
            rng.shuffle(idx_all)
            for s0 in range(0, len(idx_all), bs):
                bi = idx_all[s0:s0 + bs]
                if len(bi) < 16:
                    continue
                xb = Xtr_t[bi]
                if rng.random() < 0.5:
                    xb = xb + torch.randn_like(xb) * 0.05
                opt.zero_grad(set_to_none=True)
                loss = tail_loss(net(xb), Ytr_t[bi], Wtr_t[bi], Ntr_t[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
                sch.step()
        net.eval()
        if final:
            np.savez(os.path.join(W_DIR, f"wavlm_lr_{tag}.npz"), mu=sc.mean_.astype(np.float32), sd=sc.scale_.astype(np.float32),
                     w=np.stack(lr_W), b=np.array(lr_b, np.float32), use_xlsr=use_xlsr)
            torch.save({"d_in": D_in, "use_xlsr": use_xlsr, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}},
                       os.path.join(W_DIR, f"wavlm_mlp_{tag}.pt"))
            print(f"-> saved final wavlm weights ({time.time() - t0:.0f}s)")
            return
        with torch.no_grad():
            preds = []
            for s0 in range(0, len(Xte), 512):
                preds.append(torch.sigmoid(net(torch.from_numpy(Xte[s0:s0 + 512]).to(dev))).cpu().numpy())
            oof_mlp[te] = np.vstack(preds)
        from evalp3 import auc
        for lgi in ("vi", "en"):
            mr = te & goc & real & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            mn = te & goc & (Y[:, 0] > 0.5) & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            mg = te & goc & ((Y[:, 1] > 0.5) | (Y[:, 2] > 0.5)) & (lg == lgi) & np.isin(st, ("v6natvi", "v6naten"))
            if mr.any() and mn.any():
                print(f"  fold {f} [{lgi}] nen AUC: LR={auc(oof_lr[mn,0], oof_lr[mr,0]):.4f} MLP={auc(oof_mlp[mn,0], oof_mlp[mr,0]):.4f} | "
                      f"giong AUC: MLP={auc(np.maximum(oof_mlp[mg,1], oof_mlp[mg,2]), np.maximum(oof_mlp[mr,1], oof_mlp[mr,2])):.4f}", flush=True)

    out_p = os.path.join(OUT_CACHE, f"p3v4_wavlm_heads_{tag}.pkl")
    pickle.dump({"ids": [x[0] for x in rows], "MLP": oof_mlp, "LR": oof_lr, "fold": fo, "set": st}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({N} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    m = ResMLP(64, h=32)
    y = m(torch.randn(4, 64))
    assert y.shape == (4, 3)
    print("wavlm_heads selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["train"])
        ap.add_argument("--tag", default="w1")
        ap.add_argument("--epochs", type=int, default=25)
        ap.add_argument("--no-xlsr", action="store_true")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        train(a.tag, a.epochs, use_xlsr=not a.no_xlsr, final=a.final, seed=a.seed)
