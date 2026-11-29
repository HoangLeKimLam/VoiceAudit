# -*- coding: utf-8 -*-
"""P4 arm HGB - bo do ranh gioi theo khung tren XLS-R L12 PCA 64 (nhu detect.py) voi cac bien the, 5 fold nguoi noi, CPU.
  --ctx K        them trung binh / do lech chuan trai - phai K khung va hieu trai - phai (ngu canh rong hon ±5 cua detect.feats)
  --hardneg W    khung AM cua tep THAT ma fuse1 cham >= 0,3 duoc nhan trong so W (hoc tranh dung chung cho vu oan hien tai;
                 luu y: fuse1 OOF cua tep fold j da duoc hoc co ca fold k -> ro ri gian tiep qua trong so, ghi trong LEDGER)
  --neg R        ti le khung am giu lai (detect: 0,04)   --seed S   --iters N   --tag ten
  python -m experts.P4.arm_hgb --tag hgb_ctx8 --ctx 8            -> experts/P4/oof/hgb_ctx8.pkl + dong LEDGER
  python -m experts.P4.arm_hgb selftest"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experts.P4 import common as C


def ctx_feats(z: np.ndarray, k: int) -> np.ndarray:
    """z (T, 64) -> [detect.feats (192) | mean trai k - mean phai k (64) | log ti le std trai / phai (64)] (ham thuan)."""
    f = C.D.feats(z)
    if k <= 0:
        return f
    T = len(z)
    zp = np.pad(z, ((k, k), (0, 0)), mode="edge")
    cs = np.cumsum(np.vstack([np.zeros((1, z.shape[1]), np.float32), zp]), axis=0)
    cs2 = np.cumsum(np.vstack([np.zeros((1, z.shape[1]), np.float32), zp ** 2]), axis=0)
    idx = np.arange(T)
    ml = (cs[idx + k] - cs[idx]) / k                 # trai: [t-k, t)
    mr = (cs[idx + 2 * k] - cs[idx + k]) / k         # phai: [t, t+k)
    vl = np.maximum((cs2[idx + k] - cs2[idx]) / k - ml ** 2, 1e-6)
    vr = np.maximum((cs2[idx + 2 * k] - cs2[idx + k]) / k - mr ** 2, 1e-6)
    return np.c_[f, ml - mr, 0.5 * np.log(vl / vr)]


def run(a) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = C.items_nat()
    ids = sorted(i for i in items if items[i]["set"] in C.NAT)                  # hoc + cham tren natvi / naten (moi cfg; cham chi goc)
    f1 = C.fuse1() if a.hardneg > 1 else None
    rng = np.random.default_rng(a.seed)
    Xs, Ys, Fs, Ws = [], [], [], []
    for n, i in enumerate(ids):
        z = C.frames(i)
        y = C.D.labels(items[i]["meta"], len(z))
        y[y == 3] = 0                                                           # chi ghep (1) / xoa (2); 02 cuc bo -> am
        keep = (y > 0) | (rng.random(len(y)) < a.neg)
        w = np.ones(len(z), np.float32)
        if f1 is not None and items[i]["real"] and i in f1:
            hi = f1[i][:len(z), :2].astype(np.float32).max(1) >= 0.3
            w[hi] = a.hardneg
            keep |= hi
        Xs.append(ctx_feats(z, a.ctx)[keep]); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), items[i]["fold"])); Ws.append(w[keep])
        if (n + 1) % 3000 == 0:
            print(f"  nap {n + 1}/{len(ids)}", flush=True)
    X, Y, F, W = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Fs), np.concatenate(Ws)
    del Xs
    print(f"{a.tag}: mau hoc {len(Y)} khung {np.bincount(Y).tolist()}, {X.shape[1]} dac trung", flush=True)
    oof = {}
    for f in range(5):
        tr = F != f
        m = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.08, random_state=a.seed, class_weight="balanced" if a.balanced else None)
        m.fit(X[tr], Y[tr], sample_weight=W[tr])
        for i in [i for i in ids if items[i]["fold"] == f and items[i]["cfg"] == "goc"]:
            p = m.predict_proba(ctx_feats(C.frames(i), a.ctx))
            oof[i] = np.stack([C.D.smooth(p[:, 1]), C.D.smooth(p[:, 2])], 1)
        print(f"  fold {f} xong", flush=True)
    C.save_oof(a.tag, oof)
    C.danh_gia(a.tag, f"HGB ctx={a.ctx} neg={a.neg} hardneg={a.hardneg} seed={a.seed} iters={a.iters} bal={int(a.balanced)}")


def selftest() -> None:
    z = np.random.default_rng(0).normal(size=(50, 64)).astype(np.float32)
    assert ctx_feats(z, 0).shape == (50, 192) and ctx_feats(z, 4).shape == (50, 320)
    z2 = z.copy(); z2[25:] += 5                                                 # buoc nhay o giua -> hieu trai - phai lon nhat tai 25
    d = np.abs(ctx_feats(z2, 4)[:, 192:256]).sum(1)
    assert d.argmax() == 25, d.argmax()
    print("arm_hgb selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--tag", required=True)
        ap.add_argument("--ctx", type=int, default=0)
        ap.add_argument("--hardneg", type=float, default=1.0)
        ap.add_argument("--neg", type=float, default=0.04)
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--iters", type=int, default=200)
        ap.add_argument("--balanced", action="store_true")
        run(ap.parse_args())
