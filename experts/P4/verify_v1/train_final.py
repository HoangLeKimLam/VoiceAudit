# -*- coding: utf-8 -*-
"""P4 verify_v1 - hoc mo hinh CUOI (toan bo du lieu, khong tach fold) tu experts/P4/cache/verify_feats.pkl, cung tham so arm_verify.fit:
  model_ghep.joblib : [HGB(max_iter 300, lr 0,06, seed 0/1/2)] cot ghep (nhu `verify` 3 hat giong, trung binh logit khi cham)
  model_xoa.joblib  : HGB(..., class_weight balanced, seed 0) cot xoa (nhu `verify_bal`; score.py tron logit voi p6 cot 1 = --mix)
  surprise_ridge.joblib : Ridge(alpha 10) du doan khung ke tiep (K 4) hoc tren tep THAT natvi / naten goc (arm_surprise; dac trung 38-39)
-> experts/P4/verify_v1/weights/ + meta.json. OOF 5 fold cung cong thuc = experts/P4/oof/combo_v_vbal.pkl (da chep thanh oof_verify_v1.pkl).
  python -m experts.P4.verify_v1.train_final [--seeds 0 1 2]
  python -m experts.P4.verify_v1.train_final selftest"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
WEIGHTS = os.path.join(HERE, "weights")
HGB = dict(max_iter=300, learning_rate=0.06)


def stack_chan(F: dict, chan: int) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) cua mot kenh tu dict verify_feats (ham thuan)."""
    X = np.vstack([F[i]["X"][F[i]["c"] == chan] for i in sorted(F)])
    y = np.concatenate([F[i]["y"][F[i]["c"] == chan] for i in sorted(F)])
    return X, y


def main(seeds: list) -> None:
    import joblib
    import pickle
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import Ridge
    from experts.P4 import arm_surprise as S
    from experts.P4 import arm_verify as V
    from experts.P4 import common as C
    t0 = time.time()
    F = pickle.load(open(V.CACHE, "rb"))
    os.makedirs(WEIGHTS, exist_ok=True)
    meta = {"nguon": os.path.relpath(V.CACHE, BASE), "so_tep": len(F), "hgb": HGB, "seeds_ghep": seeds}
    Xg, yg = stack_chan(F, 0)
    ghep = [HistGradientBoostingClassifier(**HGB, random_state=s).fit(Xg, yg) for s in seeds]
    joblib.dump(ghep, os.path.join(WEIGHTS, "model_ghep.joblib"), compress=3)
    meta["ghep"] = {"n": int(len(yg)), "duong": int(yg.sum()), "iters": [int(g.n_iter_) for g in ghep]}
    Xx, yx = stack_chan(F, 1)
    xoa = HistGradientBoostingClassifier(**HGB, random_state=0, class_weight="balanced").fit(Xx, yx)
    joblib.dump(xoa, os.path.join(WEIGHTS, "model_xoa.joblib"), compress=3)
    meta["xoa"] = {"n": int(len(yx)), "duong": int(yx.sum()), "iters": int(xoa.n_iter_), "balanced": True, "mix_p6_col1": True}
    print(f"HGB xong {time.time() - t0:.0f} s: ghep {meta['ghep']}, xoa {meta['xoa']}", flush=True)
    items = C.items_nat()
    real = sorted(i for i in items if items[i]["set"] in C.NAT and items[i]["cfg"] == "goc" and items[i]["real"])
    rng = np.random.default_rng(0)
    Xs, Ys = [], []
    for i in real:
        X, Y = S.lagged(C.frames(i), 4)
        keep = rng.random(len(X)) < 0.3
        Xs.append(X[keep]); Ys.append(Y[keep])
    ridge = Ridge(alpha=10.0).fit(np.vstack(Xs), np.vstack(Ys))
    joblib.dump(ridge, os.path.join(WEIGHTS, "surprise_ridge.joblib"), compress=3)
    meta["surprise"] = {"K": 4, "c": 4.0, "alpha": 10.0, "tep_that": len(real), "khung": int(sum(len(y) for y in Ys))}
    meta["giay_hoc"] = round(time.time() - t0, 1)
    meta["kich_co_byte"] = {k: os.path.getsize(os.path.join(WEIGHTS, k + ".joblib")) for k in ("model_ghep", "model_xoa", "surprise_ridge")}
    json.dump(meta, open(os.path.join(WEIGHTS, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


def selftest() -> None:
    F = {"b": {"X": np.arange(12, dtype=np.float32).reshape(3, 4), "y": np.array([1, 0, 1], np.int8), "c": np.array([0, 1, 0], np.int8)},
         "a": {"X": np.full((2, 4), 9, np.float32), "y": np.array([0, 1], np.int8), "c": np.array([1, 1], np.int8)}}
    X, y = stack_chan(F, 0)
    assert X.shape == (2, 4) and list(y) == [1, 1] and X[0, 0] == 0 and X[1, 0] == 8
    X, y = stack_chan(F, 1)
    assert X.shape == (3, 4) and list(y) == [0, 1, 0] and X[0, 0] == 9        # "a" truoc "b" (sorted)
    print("verify_v1.train_final selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        main(ap.parse_args().seeds)
