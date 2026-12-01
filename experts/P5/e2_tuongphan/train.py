# -*- coding: utf-8 -*-
"""P5 · E2 «tuong phan»: kenh khung giong_may (ttsr) hoc sach (khong 554 tep trai chinh sach), them dac trung cua so + tuong phan voi ca tep.

Bai hoc tu E1 (lanes/P5/BAO_CAO_1011.md): diem khung thô nhieu -> vung vuot nguong ngan < 0,4 s bi decode_regions bo; lam muot 0,5 s
cho vu oan 0 % nhung chi bat 15/31 doan. E2 them:
  - trung binh z theo cua so 25 / 75 khung (0,5 / 1,5 s) va do lech chuan cua so 25;
  - tuong phan: (cua so 25 / 75) - trung vi z ca tep  -> doan chen khac phan con lai cua tep; kenh thu am chung cua tep bi tru di.
Fold: detect.person_fold (= ghep_thu). HGB dung som.
Ra (hop dong H3):
  oof_e2.pkl   {id: (T, 2) float16}  cot 0 = trung binh truot 25 khung cua p (nop), cot 1 = p lam muot 3 khung (doi chung)
  heads_e2.pkl {"ids", "P": (N, 3)}   tu diem cot 0: 0 = trung binh top-50 %, 1 = phan vi 90 %, 2 = trung binh ca tep
  OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python experts/P5/e2_tuongphan/train.py > experts/P5/e2_tuongphan/train.log 2>&1"""
from __future__ import annotations

import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from v6.boundary import detect as D  # noqa: E402

TTS = "03_chen_giong_may"
NEG_KEEP = 0.03
W_OUT = 25


def is_tts_file(meta: dict) -> bool:
    return TTS in (meta.get("level2") or []) or any(e.get("level2") == TTS for e in meta.get("edits", []))


def frame_labels(meta: dict, T: int) -> np.ndarray:
    y = np.zeros(T, np.int8)
    t = (np.arange(T) + 0.5) * D.DT
    for e in meta.get("edits", []):
        if e.get("level2") != TTS:
            continue
        if e.get("kind") == "global" or e.get("start") is None:
            y[:] = 1
        else:
            y[(t >= e["start"]) & (t <= e["end"])] = 1
    if not y.any() and is_tts_file(meta):
        y[:] = 1
    return y


def mav(x: np.ndarray, w: int) -> np.ndarray:
    """Trung binh truot cua so w (giu do dai, dem bien bang gia tri mep) theo truc 0; x (T,) hoac (T, d)."""
    if w <= 1:
        return x
    x2 = x if x.ndim == 2 else x[:, None]
    p = np.pad(x2, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.r_[np.zeros((1, x2.shape[1]), p.dtype), p], axis=0)
    out = (c[w:] - c[:-w]) / w
    return out if x.ndim == 2 else out[:, 0]


def feats(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float32)
    med = np.median(z, axis=0, keepdims=True)
    m25, m75 = mav(z, 25), mav(z, 75)
    s25 = np.sqrt(np.maximum(mav(z * z, 25) - m25 * m25, 0))
    return np.hstack([D.feats(z), m25, s25, m25 - med, m75 - med]).astype(np.float32)


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=25, random_state=0)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    items = D.load_items()
    ids = sorted(items)
    rng = np.random.default_rng(0)
    print(f"{len(ids)} tep · giong may {sum(is_tts_file(items[i]['meta']) for i in ids)}", flush=True)
    Xs, Ys, Fs = [], [], []
    for n, i in enumerate(ids):
        z = np.load(os.path.join(D.FR, i + ".npy"))
        y = frame_labels(items[i]["meta"], len(z))
        keep = (y > 0) | (rng.random(len(y)) < NEG_KEEP)
        Xs.append(feats(z)[keep]); Ys.append(y[keep]); Fs.append(np.full(int(keep.sum()), items[i]["fold"], np.int8))
        if (n + 1) % 5000 == 0:
            print(f"  nap {n + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    X, Y, F = np.vstack(Xs), np.concatenate(Ys), np.concatenate(Fs)
    del Xs
    print(f"khung hoc {len(Y)} x {X.shape[1]} (duong {int(Y.sum())})", flush=True)
    oof, heads = {}, {}
    for f in range(5):
        tr = F != f
        w = np.where(Y[tr] == 1, (Y[tr] == 0).sum() / max(1, (Y[tr] == 1).sum()) / 4, 1.0)
        m = model()
        m.fit(X[tr], Y[tr], sample_weight=w)
        te = [i for i in ids if items[i]["fold"] == f]
        for i in te:
            p = m.predict_proba(feats(np.load(os.path.join(D.FR, i + ".npy"))))[:, 1].astype(np.float32)
            p25 = mav(p, W_OUT)
            oof[i] = np.stack([p25, D.smooth(p)], 1).astype(np.float16)
            s = np.sort(p25)[::-1]
            heads[i] = (float(s[: max(1, len(s) // 2)].mean()), float(np.quantile(p25, 0.9)), float(p25.mean()))
        print(f"  fold {f + 1}/5 xong ({len(te)} tep, {m.n_iter_} vong)  {time.time() - t0:.0f}s", flush=True)
    pickle.dump(oof, open(os.path.join(HERE, "oof_e2.pkl"), "wb"))
    hid = sorted(heads)
    pickle.dump({"ids": hid, "P": np.array([heads[i] for i in hid], np.float32)}, open(os.path.join(HERE, "heads_e2.pkl"), "wb"))
    print(f"xong {time.time() - t0:.0f}s -> {HERE}", flush=True)


if __name__ == "__main__":
    main()
