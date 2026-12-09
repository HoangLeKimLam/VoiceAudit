# -*- coding: utf-8 -*-
"""P3 v4 Tang 2 (KHUNG): Clean Physics-Guided Frame Stacker (LightGBM, 5 fold theo NGUOI NOI, KHONG nhiem fuse1 truoc 20/10!).

Ket hop OOF tang 1:
  - `xlsr_lora` (3 kenh khung: den, voi_dsp, voi_vc -> logit, tru trung vi tep, trung binh truot 9 & 25 khung, lech cuc bo - tep)
  - `spec2d_frame` (3 kenh khung -> tuong tu)
  - `rich_physics` (12 dac trung vat ly: |delta F0|, cong >=1.85 nc, formant_warp bat asetrate, hnr_hi, musical_noise, phase_dev, ...)
  - `ff` cot loi (5 dac trung: do sau san nhieu, F0, V, AP, E_tot tuong doi)
  - (Tuy chon `--with-v2st2` de do ablate co/khong st2 p3_v2!)

Loi the:
  - Hoc tren TOAN BO 8 bo (natvi, naten, benign, p3nen, p3ai_nen, p3giong, p3vc, p3dai) voi trong so am cung cuc manh!
  - Thay dong thoi ca `den` va `voi_dsp`/`voi_vc` + `|delta F0|` -> chong cheo Req 5, giam vu oan < 2 nc & nhieu nguoi noi, bat `asetrate`!
  - Suy luan CPU 300 s (15.000 khung): < 0,1 s!

CLI:
  python experts/P3/p3_v4/src/frame_stack_v4.py train --lora p3v4_lora_lora1.pkl --s2df p3v4_s2df_s2df1.pkl [--tag stk1] [--final]
  python experts/P3/p3_v4/src/frame_stack_v4.py selftest"""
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
for p in (BASE, V2_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
FF_DIR = os.path.join(CACHE, "p3v2_ff")
RP_DIR = os.path.join(CACHE, "p3v4_rphys")


def lg(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float32), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _expand_branch(P: np.ndarray, is_logit: bool = False) -> np.ndarray:
    """Tu xac suat HOAC logit khung (T, 3) -> (T, 18): [logit(3), logit-med(3), roll9(3), roll25(3), roll25-med(3), q95(3)] (ham thuan)."""
    L = np.asarray(P, np.float32) if is_logit else lg(P)           # (T, 3)
    med = np.median(L, axis=0, keepdims=True)
    r9 = uniform_filter1d(L, 9, axis=0, mode="nearest")
    r25 = uniform_filter1d(L, 25, axis=0, mode="nearest")
    q95 = np.broadcast_to(np.quantile(r25, 0.95, axis=0, keepdims=True), L.shape)
    return np.hstack([L, L - med, r9, r25, r25 - med, q95]).astype(np.float32)


def build_stack_feats(p_lora: np.ndarray, p_s2df: np.ndarray, rphys: np.ndarray, ff: np.ndarray, lora_logit: bool = False, s2df_logit: bool = False) -> np.ndarray:
    """Ghep dac trung tang 2 (T, 18+18+12+7 = 55) float32 (ham thuan)."""
    from feats import COL
    T = min(len(p_lora), len(p_s2df), len(rphys), len(ff))
    f1 = _expand_branch(p_lora[:T], is_logit=lora_logit)           # 18
    f2 = _expand_branch(p_s2df[:T], is_logit=s2df_logit)           # 18
    rp = np.nan_to_num(rphys[:T].astype(np.float32))               # 12
    # 7 core ff features: E - med, V, roll25(V), AP - med, E_lo - med, E_hi - med, HOLE - med
    ff32 = ff[:T].astype(np.float32)
    et = ff32[:, COL["E"]]
    v = ff32[:, COL["V"]]
    ap = ff32[:, COL["AP"]]
    hole = ff32[:, COL["HOLE"]]
    elo = ff32[:, :4].mean(1)
    ehi = ff32[:, 10:16].mean(1)
    fc = np.column_stack([
        et - np.median(et),
        v,
        uniform_filter1d(v, 25, mode="nearest"),
        ap - np.median(ap),
        elo - np.median(elo),
        ehi - np.median(ehi),
        hole - np.median(hole),
    ]).astype(np.float32)
    return np.nan_to_num(np.hstack([f1, f2, rp, fc]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def train(lora_pkl: str, s2df_pkl: str, tag: str, final: bool, jobs: int) -> None:
    import lightgbm as lgb
    import data_index as DI

    warnings.filterwarnings("ignore")
    t0 = time.time()
    raw_lora = pickle.load(open(os.path.join(CACHE, lora_pkl), "rb"))
    raw_s2df = pickle.load(open(os.path.join(CACHE, s2df_pkl), "rb"))
    D_lora, lora_is_l = raw_lora["frames"], bool(raw_lora.get("is_logit"))
    D_s2df, s2df_is_l = raw_s2df["frames"], bool(raw_s2df.get("is_logit"))
    recs = DI.load_all_records(include_app=True)

    # Load usable file list (subsampling frames per file for fast, balanced LightGBM training!)
    ids_all = []
    for i, r in sorted(recs.items()):
        if i in D_lora and i in D_s2df and os.path.exists(os.path.join(RP_DIR, i + ".npy")) and os.path.exists(os.path.join(FF_DIR, i + ".npy")):
            ids_all.append(i)
    print(f"frame_stack_v4: {len(ids_all)} tep hop le · {time.time() - t0:.0f}s", flush=True)

    # Precompute sampled training rows per file (stride 3 on normal frames, stride 1 on positive / hard-neg frames -> ~2.5M rows!)
    rng = np.random.default_rng(42)
    X_list, Y_list, W_list, F_list = [], [], [], []
    for i in ids_all:
        r = recs[i]
        if not r["train_ok"]:
            continue
        pl = D_lora[i]
        ps = D_s2df[i]
        rp = np.load(os.path.join(RP_DIR, i + ".npy"))
        ff = np.load(os.path.join(FF_DIR, i + ".npy"))
        X = build_stack_feats(pl, ps, rp, ff, lora_logit=lora_is_l, s2df_logit=s2df_is_l)
        T = len(X)
        yd, yvd, yvc, ign, hdn, hvn = DI.frame_targets_3ch(r["meta"], T, r["kind"])
        y3 = np.stack([yd, yvd, yvc], 1).astype(np.float32)
        w_base = 1.0 if r["cfg"] == "goc" else 0.5
        w3 = np.ones((T, 3), np.float32) * w_base
        for c in range(3):
            if y3[:, c].all():
                w3[:, c] *= 0.25
        if r["real"]:
            w3 *= 3.0
        if r["set"] == "v6benign":
            w3 *= 2.0
        w3[hdn, 0] = 12.0 * w_base
        w3[hvn, 1] = 15.0 * w_base
        w3[hvn, 2] = 12.0 * w_base
        w3[ign, :] = 0.0
        # Subsample frames: keep every 2nd frame for positives / hard-neg, every 4th for background (capped at 160 frames/file)
        imp = (yd | yvd | yvc | hdn | hvn) & (~ign)
        idx = np.where(imp)[0][::2]
        bg = np.where((~imp) & (~ign))[0][::4]
        pick = np.sort(np.concatenate([idx, bg]))
        if len(pick) > 180:
            pick = np.sort(rng.choice(pick, 180, replace=False))
        if len(pick) == 0:
            continue
        X_list.append(X[pick])
        Y_list.append(y3[pick])
        W_list.append(w3[pick])
        F_list.append(np.full(len(pick), r["fold"], np.int8))

    Xtr_all = np.vstack(X_list)
    Ytr_all = np.vstack(Y_list)
    Wtr_all = np.vstack(W_list)
    Ftr_all = np.concatenate(F_list)
    del X_list, Y_list, W_list, F_list
    print(f"  bang huan luyen: {Xtr_all.shape} · {time.time() - t0:.0f}s", flush=True)

    prm = dict(
        objective="binary", learning_rate=0.04, num_leaves=31, min_data_in_leaf=80,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        lambda_l2=8.0, num_threads=jobs, verbose=-1, seed=7,
    )
    W_DIR = os.path.join(V4_DIR, "weights")
    os.makedirs(W_DIR, exist_ok=True)
    if final:
        for k, nm in enumerate(("den", "voi_dsp", "voi_vc")):
            m = lgb.train(prm, lgb.Dataset(Xtr_all, Ytr_all[:, k], weight=Wtr_all[:, k]), num_boost_round=500)
            p_out = os.path.join(W_DIR, f"lgb_stack_{tag}_{nm}.txt")
            m.save_model(p_out)
            print(f"  saved final {p_out} · {time.time() - t0:.0f}s", flush=True)
        return

    # 5-fold OOF prediction
    models = {}
    for f in range(5):
        m_tr = Ftr_all != f
        for k in range(3):
            models[(f, k)] = lgb.train(
                prm,
                lgb.Dataset(Xtr_all[m_tr], Ytr_all[m_tr, k], weight=Wtr_all[m_tr, k]),
                num_boost_round=450,
            )
        print(f"  fold {f} LightGBM xong · {time.time() - t0:.0f}s", flush=True)

    out_f = {}
    for n, i in enumerate(ids_all):
        f = recs[i]["fold"]
        X = build_stack_feats(D_lora[i], D_s2df[i], np.load(os.path.join(RP_DIR, i + ".npy")), np.load(os.path.join(FF_DIR, i + ".npy")), lora_logit=lora_is_l, s2df_logit=s2df_is_l)
        p = np.clip(np.column_stack([models[(f, k)].predict(X, raw_score=True) for k in range(3)]), -30.0, 30.0).astype(np.float16)
        out_f[i] = p
    out_p = os.path.join(CACHE, f"p3v4_stack_{tag}.pkl")
    pickle.dump({"frames": out_f, "is_logit": True}, open(out_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out_p} ({len(out_f)} tep, {time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    T = 100
    X = build_stack_feats(rng.uniform(0.1, 0.9, (T, 3)), rng.uniform(0.1, 0.9, (T, 3)), rng.normal(0, 1, (T, 12)), rng.normal(0, 1, (T, 40)))
    assert X.shape == (T, 55) and np.isfinite(X).all()
    print("frame_stack_v4 selftest dat", X.shape)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("cmd", choices=["train"])
        ap.add_argument("--lora", required=True)
        ap.add_argument("--s2df", required=True)
        ap.add_argument("--tag", default="stk1")
        ap.add_argument("--jobs", type=int, default=12)
        ap.add_argument("--final", action="store_true")
        a = ap.parse_args()
        train(a.lora, a.s2df, a.tag, a.final, a.jobs)
