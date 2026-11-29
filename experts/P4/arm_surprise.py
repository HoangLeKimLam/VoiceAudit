# -*- coding: utf-8 -*-
"""P4 arm H3 "do bat ngo" - bo du doan khung ke tiep hoc CHI tren tep THAT (fold khac), tu giam sat, khong can nhan sua.
  z_t ~ Ridge([z_{t-K} .. z_{t-1}]) ; bat ngo s_t = ||z_t - z^_t||^2 / trung vi s cua tep ; p_t = 1 - exp(-s_t / c).
  Xuat: experts/P4/oof/surprise.pkl (T, 1) p_t cho moi tep natvi / naten goc (dung lam dac trung cho arm_verify / arm_stack),
        va arm "surp_mean": cot ghep = xoa = sigmoid((logit fuse1 + logit p) / 2) -> LEDGER (xem ket hop tho co loi khong).
  python -m experts.P4.arm_surprise [--K 4] [--c 4.0]
  python -m experts.P4.arm_surprise selftest"""
from __future__ import annotations

import argparse
import pickle
import sys

import numpy as np
from sklearn.linear_model import Ridge

from experts.P4 import common as C

EPS = 1e-4


def lagged(z: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """(X: (T-K, K*d) cac khung truoc, Y: (T-K, d) khung hien tai) (ham thuan)."""
    X = np.concatenate([z[k:len(z) - K + k] for k in range(K)], 1)
    return X, z[K:]


def surprise(z: np.ndarray, m: Ridge, K: int, c: float) -> np.ndarray:
    """p_t (T,) trong 0-1; K khung dau = 0 (ham thuan khi m co dinh)."""
    X, Y = lagged(z, K)
    s = ((Y - m.predict(X)) ** 2).sum(1)
    s = s / (np.median(s) + 1e-6)
    return np.r_[np.zeros(K, np.float32), (1 - np.exp(-s / c)).astype(np.float32)]


def run(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = C.items_nat()
    ids = sorted(i for i in items if items[i]["set"] in C.NAT and items[i]["cfg"] == "goc")
    real = [i for i in ids if items[i]["real"]]
    rng = np.random.default_rng(0)
    f1 = C.fuse1()
    surp, comb = {}, {}
    for f in range(5):
        Xs, Ys = [], []
        for i in real:
            if items[i]["fold"] == f:
                continue
            X, Y = lagged(C.frames(i), a.K)
            keep = rng.random(len(X)) < 0.3
            Xs.append(X[keep]); Ys.append(Y[keep])
        m = Ridge(alpha=a.alpha).fit(np.vstack(Xs), np.vstack(Ys))
        for i in [i for i in ids if items[i]["fold"] == f]:
            p = surprise(C.frames(i), m, a.K, a.c)
            surp[i] = p[:, None]
            b = f1[i][:len(p), :2].astype(np.float32)
            n = min(len(b), len(p))
            lb, lp = np.log(np.clip(b[:n], EPS, 1 - EPS) / (1 - np.clip(b[:n], EPS, 1 - EPS))), np.log(np.clip(p[:n, None], EPS, 1 - EPS) / (1 - np.clip(p[:n, None], EPS, 1 - EPS)))
            comb[i] = 1 / (1 + np.exp(-(lb + lp) / 2))
        print(f"  fold {f} xong ({sum(items[i]['fold'] == f for i in ids)} tep)", flush=True)
    C.save_oof("surprise", surp)
    C.save_oof("surp_mean", comb)
    # AUC tai moc that (biet vi tri): khung cach moc <= 60 ms vs khung khac, rieng ghep / xoa
    from sklearn.metrics import roc_auc_score
    for name, cl in (("ghep", 1), ("xoa", 2)):
        yy, pp = [], []
        for i in ids:
            y = C.D.labels(items[i]["meta"], len(surp[i]))
            if (y == cl).any():
                yy.append((y == cl).astype(int)); pp.append(surp[i][:, 0])
        print(f"surprise AUC khung {name} (tep co moc {name}): {roc_auc_score(np.concatenate(yy), np.concatenate(pp)):.3f}", flush=True)
    C.danh_gia("surp_mean", f"H3 surprise K={a.K} c={a.c} alpha={a.alpha}, trung binh logit voi fuse1 ca hai cot")


def selftest() -> None:
    rng = np.random.default_rng(0)
    z = np.cumsum(rng.normal(scale=0.1, size=(300, 8)), 0).astype(np.float32)          # buoc ngau nhien: du doan duoc
    z[150:] += 3.0                                                                      # buoc nhay -> bat ngo tai 150
    X, Y = lagged(z, 3)
    assert X.shape == (297, 24) and Y.shape == (297, 8)
    m = Ridge(alpha=1.0).fit(X, Y)
    p = surprise(z, m, 3, 4.0)
    assert len(p) == 300 and p[150] == p.max() and p[:3].sum() == 0
    print("arm_surprise selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--K", type=int, default=4)
        ap.add_argument("--c", type=float, default=4.0)
        ap.add_argument("--alpha", type=float, default=10.0)
        run(ap.parse_args())
