# -*- coding: utf-8 -*-
"""P4 arm STACK / ENS - ket hop theo khung cac cot OOF da co (fuse1 6 cot + cac arm P4) thanh ghep / xoa moi.
  ens:   trung binh logit cac OOF (T, 2) cua cac arm (vd 3 hat giong HGB)      python -m experts.P4.arm_stack ens --tag ens_hgb --arms hgb_ctx8_s0 hgb_ctx8_s1
  stack: HGB theo khung tren [fuse1 6 cot + ctx ±5 | cac arm | surprise], hoc tren OOF cac fold khac (ro ri gian tiep nhu arm_hgb --hardneg, ghi LEDGER)
         python -m experts.P4.arm_stack stack --tag stack1 --arms hgb_ctx8_s0 surprise
  python -m experts.P4.arm_stack selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C

EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ens(mats: list) -> np.ndarray:
    """trung binh logit, cat ve do dai ngan nhat (ham thuan)."""
    n = min(len(m) for m in mats)
    return 1 / (1 + np.exp(-np.mean([_logit(m[:n, :2]) for m in mats], 0)))


def stack_feats(cols: np.ndarray, k: int = 5) -> np.ndarray:
    """cols (T, d) -> [logit | trung binh ±k | logit - trung binh ±k | max ±k] (ham thuan)."""
    L = _logit(cols)
    T = len(L)
    cs = np.cumsum(np.pad(L, ((k + 1, k), (0, 0)), mode="edge"), 0)
    ma = ((cs[2 * k + 1:] - cs[:-2 * k - 1]) / (2 * k + 1))[:T]
    mx = np.stack([np.pad(L, ((k, k), (0, 0)), mode="edge")[t:t + 2 * k + 1].max(0) for t in range(T)]) if T else L
    return np.c_[L, ma, L - ma, mx]


def load_arm(name: str) -> dict:
    if name == "fuse1":
        return {i: v[:, :2] for i, v in C.fuse1().items()}
    return pickle.load(open(os.path.join(C.OOF_DIR, f"{name}.pkl"), "rb"))


def run(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = C.items_nat()
    f1 = C.fuse1()
    arms = [load_arm(n) for n in a.arms]
    ids = sorted(i for i in items if items[i]["set"] in C.NAT and items[i]["cfg"] == "goc" and i in f1 and all(i in m for m in arms))
    if a.step == "ens":
        C.save_oof(a.tag, {i: ens([m[i].astype(np.float32) for m in arms]) for i in ids})
        C.danh_gia(a.tag, "ENS trung binh logit: " + " ".join(a.arms))
        return
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(0)

    def X_of(i):
        n = min(len(f1[i]), *(len(m[i]) for m in arms))
        cols = np.concatenate([f1[i][:n].astype(np.float32)] + [np.asarray(m[i][:n], np.float32).reshape(n, -1) for m in arms], 1)
        return stack_feats(cols)
    Xs, Ys, Fs = [], [], []
    for i in ids:
        X = X_of(i)
        y = C.D.labels(items[i]["meta"], len(X)); y[y == 3] = 0
        keep = (y > 0) | (rng.random(len(y)) < 0.08)
        Xs.append(X[keep]); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), items[i]["fold"]))
    X, Y, F = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Fs)
    print(f"stack {a.tag}: {len(Y)} khung, {X.shape[1]} dac trung, {np.bincount(Y).tolist()}", flush=True)
    oof = {}
    for f in range(5):
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, random_state=0).fit(X[F != f], Y[F != f])
        for i in [i for i in ids if items[i]["fold"] == f]:
            p = m.predict_proba(X_of(i))
            oof[i] = np.stack([C.D.smooth(p[:, 1]), C.D.smooth(p[:, 2])], 1)
        print(f"  fold {f} xong", flush=True)
    C.save_oof(a.tag, oof)
    C.danh_gia(a.tag, "STACK HGB khung tren fuse1 + " + " ".join(a.arms) + " (ro ri gian tiep qua OOF)")


def selftest() -> None:
    a = np.full((10, 2), 0.2, np.float32); b = np.full((12, 2), 0.8, np.float32)
    e = ens([a, b])
    assert e.shape == (10, 2) and np.allclose(e, 0.5, atol=1e-5)
    X = stack_feats(np.full((7, 3), 0.3, np.float32))
    assert X.shape == (7, 12) and np.allclose(X[:, 6:9], 0, atol=1e-5)
    print("arm_stack selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("step", choices=["ens", "stack"])
        ap.add_argument("--tag", required=True)
        ap.add_argument("--arms", nargs="+", required=True)
        run(ap.parse_args())
