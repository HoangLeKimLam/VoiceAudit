# -*- coding: utf-8 -*-
"""P3 v5 Tang 2 (KHUNG): Clean Physics + 2-Edge-Guard LightGBM Stacker (65 dac trung: lora_v5 + s2df_v5 + rich_physics + ff + 10 edge_guard).
Hoc tren TOAN BO 9 bo (natvi, naten, benign, p3nen, p3ai_nen, p3giong, p3vc, p3dai, p3nen_tn) voi trong so am cung rat cao tren p3nen_tn (1 mep)!
CLI: python experts/P3/p3_v5/src/train_stack_v5.py --lora p3v4_lora_lora_v5.pkl --s2df p3v4_s2df_s2df_v5.pkl [--tag stk_v5] [--final]"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import zlib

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
RP_DIR = os.path.join(CACHE, "p3v4_rphys")
ED_DIR = os.path.join(CACHE, "p3v5_edge")
W5 = os.path.join(V5_DIR, "weights")


def build_stack_v5_feats(p_lora: np.ndarray, p_s2df: np.ndarray, rphys: np.ndarray, ff: np.ndarray, edge_f: np.ndarray, lora_logit: bool = True, s2df_logit: bool = True) -> np.ndarray:
    """(T, 55 + 10 = 65) float32: 55 dac trung frame_stack_v4 + 10 dac trung 2-mep vs 1-mep edge_guard (ham thuan)."""
    from frame_stack_v4 import build_stack_feats
    T = min(len(p_lora), len(p_s2df), len(rphys), len(ff), len(edge_f))
    base55 = build_stack_feats(p_lora[:T], p_s2df[:T], rphys[:T], ff[:T], lora_logit=lora_logit, s2df_logit=s2df_logit)
    ed = np.nan_to_num(edge_f[:T].astype(np.float32))
    return np.hstack([base55, ed]).astype(np.float32)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--s2df", required=True)
    ap.add_argument("--tag", default="stk_v5")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=350)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    import lightgbm as lgb
    import data_index as DI

    t0 = time.time()
    d_lo = pickle.load(open(os.path.join(CACHE, a.lora), "rb"))
    d_s2 = pickle.load(open(os.path.join(CACHE, a.s2df), "rb"))
    lo_f, s2_f = d_lo["frames"], d_s2["frames"]
    lo_l, s2_l = bool(d_lo.get("is_logit")), bool(d_s2.get("is_logit"))
    recs = DI.load_all_records(include_app=True)
    ids = [i for i in sorted(recs) if i in lo_f and i in s2_f and os.path.exists(os.path.join(RP_DIR, i + ".npy")) and os.path.exists(os.path.join(FF_DIR, i + ".npy")) and os.path.exists(os.path.join(ED_DIR, i + ".npy"))]
    print(f"train_stack_v5 [{a.tag}]: {len(ids)} files (lora_l={lo_l}, s2df_l={s2_l})", flush=True)

    # Pre-sample training frames once
    tr_X, tr_Y, tr_W, tr_F = {}, {}, {}, {}
    for rid in ids:
        r = recs[rid]
        if not r["train_ok"]:
            continue
        X = build_stack_v5_feats(lo_f[rid], s2_f[rid], np.load(os.path.join(RP_DIR, rid + ".npy")), np.load(os.path.join(FF_DIR, rid + ".npy")), np.load(os.path.join(ED_DIR, rid + ".npy")), lo_l, s2_l)
        T = len(X)
        yd, yvd, yvc, ign, hd, hv = DI.frame_targets_3ch(r["meta"], T, r["kind"])
        whole = yd.all() or yvd.all() or yvc.all()
        is_tn = (r["set"] == "p3nen_tn" and r["real"])
        step = 2 if (is_tn or (r["real"] and r["cfg"] == "goc")) else (4 if whole else 3)
        sel = np.zeros(T, bool)
        sel[np.random.default_rng(zlib.crc32(rid.encode())).integers(0, step)::step] = True
        sel |= (yd | yvd | yvc) & ~whole
        sel |= hd | hv
        sel &= ~ign
        if not sel.any():
            continue
        w = np.ones((T, 3), np.float32)
        if r["real"]:
            w[:, :] = 4.0
        if hd.any():
            w[hd, 0] = 10.0 if is_tn else 8.0   # VERY strong negative weight on 1-edge natural bg changes!
        if hv.any():
            w[hv, 1] = 8.0
            w[hv, 2] = 8.0
        for c, y in enumerate((yd, yvd, yvc)):
            if y.any() and not y.all():
                w[y, c] = 2.5
        if r["cfg"] != "goc":
            w *= 0.5
        Y = np.column_stack([yd, yvd, yvc]).astype(np.float32)
        tr_X[rid] = X[sel]
        tr_Y[rid] = Y[sel]
        tr_W[rid] = w[sel]
        tr_F[rid] = r["fold"]
    print(f"sampled {len(tr_X)} train files ({time.time() - t0:.1f}s)", flush=True)

    params = dict(
        objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=10.0,
        n_jobs=a.jobs, verbose=-1, seed=0,
    )
    oof_f: dict[str, np.ndarray] = {}
    for f in range(5):
        tf0 = time.time()
        t_ids = [i for i in tr_X if tr_F[i] != f]
        X_t = np.vstack([tr_X[i] for i in t_ids])
        Y_t = np.vstack([tr_Y[i] for i in t_ids])
        W_t = np.vstack([tr_W[i] for i in t_ids])
        bs = [lgb.train(params, lgb.Dataset(X_t, Y_t[:, c], weight=W_t[:, c]), num_boost_round=a.rounds) for c in range(3)]
        v_ids = [i for i in ids if recs[i]["fold"] == f]
        for rid in v_ids:
            X = build_stack_v5_feats(lo_f[rid], s2_f[rid], np.load(os.path.join(RP_DIR, rid + ".npy")), np.load(os.path.join(FF_DIR, rid + ".npy")), np.load(os.path.join(ED_DIR, rid + ".npy")), lo_l, s2_l)
            oof_f[rid] = np.column_stack([b.predict(X, raw_score=True) for b in bs]).astype(np.float16)
        print(f"  fold {f} done (va={len(v_ids)}, {time.time() - tf0:.1f}s)", flush=True)

    out_p = os.path.join(CACHE, f"p3v5_stack_{a.tag}.pkl")
    pickle.dump({"frames": oof_f, "is_logit": True}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(oof_f)} files)", flush=True)

    if a.final:
        os.makedirs(W5, exist_ok=True)
        t_ids = list(tr_X.keys())
        X_t = np.vstack([tr_X[i] for i in t_ids])
        Y_t = np.vstack([tr_Y[i] for i in t_ids])
        W_t = np.vstack([tr_W[i] for i in t_ids])
        for c, nm in enumerate(("den", "voi_dsp", "voi_vc")):
            b = lgb.train(params, lgb.Dataset(X_t, Y_t[:, c], weight=W_t[:, c]), num_boost_round=a.rounds)
            b.save_model(os.path.join(W5, f"lgb_stack_{a.tag}_{nm}.txt"))
        print(f"-> saved final stack weights to {W5} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
