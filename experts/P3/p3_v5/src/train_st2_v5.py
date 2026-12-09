# -*- coding: utf-8 -*-
"""P3 v5 CPU LightGBM khung (`st2_v5`) — hoc lai dung luat 01/12 (nen_cuc_bo_ky = 02!) + ket hop `fuse1` + 10 dac trung 2-mep vs 1-mep (`edge_guard`).
Hoc OOF 5-fold theo nguoi noi tren natvi / naten / benign (co fuse1), xuat raw logit (.tmp_v6/cache/p3v5_st2.pkl) va trong so --final.
CLI: python experts/P3/p3_v5/src/train_st2_v5.py [--jobs 12] [--final]"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

os.environ["P3_RULE_0112"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
V5_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V5_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
V2_DIR = os.path.join(P3_DIR, "p3_v2")
V4_SRC = os.path.join(P3_DIR, "p3_v4", "src")
for p in (BASE, V2_DIR, V4_SRC, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
FF_DIR = os.path.join(CACHE, "p3v2_ff")
ED_DIR = os.path.join(CACHE, "p3v5_edge")
W5 = os.path.join(V5_DIR, "weights")


def build_st2_v5_feats(ff: np.ndarray, z: np.ndarray, P_fuse1: np.ndarray, edge_f: np.ndarray) -> np.ndarray:
    """Ghep ctxfeat(drop=True, rel=True) + stack_feats(fuse1) + 10 edge_frame_feats -> (T, D) float32 (ham thuan)."""
    import ctxfeat
    from train_frames import keep_cols, stack_feats
    T = min(len(ff), len(z), len(edge_f))
    X = ctxfeat.ctx_feats(ff[:T], z[:T])[:, keep_cols(True, True)]
    S = stack_feats(P_fuse1, T)
    E = np.nan_to_num(edge_f[:T].astype(np.float32))
    return np.hstack([X, S, E]).astype(np.float32)


def _load_one(args: tuple):
    rid, meta, cfg, real, P, mode = args
    from train_frames import frame_labels, zpath
    ffp = os.path.join(FF_DIR, rid + ".npy")
    zp = zpath(rid)
    edp = os.path.join(ED_DIR, rid + ".npy")
    if not (os.path.exists(ffp) and os.path.exists(zp) and os.path.exists(edp)):
        return None
    X = build_st2_v5_feats(np.load(ffp), np.load(zp), P, np.load(edp))
    if mode == "full":
        return rid, X
    T = len(X)
    yd, yv, ign, ky = frame_labels(meta, T)
    whole = yd.all() or yv.all()
    step = 2 if (real and cfg == "goc") else (4 if whole else 3)
    sel = np.zeros(T, bool)
    sel[np.random.default_rng(zlib.crc32(rid.encode())).integers(0, step)::step] = True
    sel |= (yd | yv) & ~whole
    sel |= ky
    sel &= ~ign
    w = np.ones(T, np.float32)
    if real:
        w[:] = 6.0 if ky.any() else 3.5
        w[ky] = 10.0
    elif (yd | yv).any() and not whole:
        w[yd | yv] = 2.5
    if cfg != "goc":
        w *= 0.5
    return rid, X[sel], yd[sel], yv[sel], w[sel]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=350)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    import lightgbm as lgb
    import data_index as DI

    t0 = time.time()
    f1 = pickle.load(open(os.path.join(CACHE, "boundary_oof_fuse1.pkl"), "rb"))
    recs = DI.load_all_records(include_extra=(), include_app=True)
    # Only records present in fuse1 (natvi, naten, benign)
    ids = [i for i in sorted(recs) if i in f1]
    print(f"train_st2_v5: loading {len(ids)} core records (01/12 labels + fuse1 + edge_guard)...", flush=True)

    tasks_tr = [(i, recs[i]["meta"], recs[i]["cfg"], recs[i]["real"], f1[i], "train") for i in ids]
    tr_data = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for res in ex.map(_load_one, tasks_tr, chunksize=64):
            if res is not None:
                tr_data[res[0]] = res[1:]

    eval_ids = [i for i in ids if recs[i]["cfg"] == "goc" and i in tr_data]
    tasks_ev = [(i, recs[i]["meta"], recs[i]["cfg"], recs[i]["real"], f1[i], "full") for i in eval_ids]
    ev_X = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for res in ex.map(_load_one, tasks_ev, chunksize=64):
            if res is not None:
                ev_X[res[0]] = res[1]
    print(f"loaded tr={len(tr_data)}, ev={len(ev_X)} ({time.time() - t0:.1f}s)", flush=True)

    params = dict(
        objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=8.0,
        n_jobs=a.jobs, verbose=-1, seed=0,
    )
    oof_logits: dict[str, np.ndarray] = {}
    for f in range(5):
        tf0 = time.time()
        tr_ids = [i for i in tr_data if recs[i]["fold"] != f]
        va_ids = [i for i in eval_ids if recs[i]["fold"] == f and i in ev_X]
        X_tr = np.vstack([tr_data[i][0] for i in tr_ids])
        yd_tr = np.concatenate([tr_data[i][1] for i in tr_ids]).astype(np.float32)
        yv_tr = np.concatenate([tr_data[i][2] for i in tr_ids]).astype(np.float32)
        w_tr = np.concatenate([tr_data[i][3] for i in tr_ids])

        bd = lgb.train(params, lgb.Dataset(X_tr, yd_tr, weight=w_tr), num_boost_round=a.rounds)
        bv = lgb.train(params, lgb.Dataset(X_tr, yv_tr, weight=w_tr), num_boost_round=a.rounds)
        for i in va_ids:
            X = ev_X[i]
            ld = bd.predict(X, raw_score=True)
            lv = bv.predict(X, raw_score=True)
            oof_logits[i] = np.column_stack([ld, lv]).astype(np.float16)
        print(f"  fold {f} done (va={len(va_ids)}, {time.time() - tf0:.1f}s)", flush=True)

    out_p = os.path.join(CACHE, "p3v5_st2.pkl")
    pickle.dump({"frames": oof_logits, "is_logit": True}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(oof_logits)} files)", flush=True)

    if a.final:
        os.makedirs(W5, exist_ok=True)
        tr_ids = list(tr_data.keys())
        X_tr = np.vstack([tr_data[i][0] for i in tr_ids])
        yd_tr = np.concatenate([tr_data[i][1] for i in tr_ids]).astype(np.float32)
        yv_tr = np.concatenate([tr_data[i][2] for i in tr_ids]).astype(np.float32)
        w_tr = np.concatenate([tr_data[i][3] for i in tr_ids])
        bd = lgb.train(params, lgb.Dataset(X_tr, yd_tr, weight=w_tr), num_boost_round=a.rounds)
        bv = lgb.train(params, lgb.Dataset(X_tr, yv_tr, weight=w_tr), num_boost_round=a.rounds)
        bd.save_model(os.path.join(W5, "lgb_st2_v5_den.txt"))
        bv.save_model(os.path.join(W5, "lgb_st2_v5_voi.txt"))
        print(f"-> saved final st2_v5 weights to {W5} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
