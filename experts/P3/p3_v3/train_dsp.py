# -*- coding: utf-8 -*-
"""P3 v3 — nhanh CHI VAT LY (khong khung XLS-R, khong fuse1) cho kenh khung `den` va dau `nen`, hoc tren natvi / naten (+ tuy chon bo
`p3nen` cap doi chung khu on), 5 fold THEO NGUOI NOI (person_fold(meta); p3nen giu person cua ban goc -> cung fold). Tep cong cu GIU KIN
cua p3nen (meta.giu_kin) KHONG vao tap hoc. Benign `ns3` nhan cu (train_frames.nhan_cu_mau_thuan) cung bo.

  khung den: LightGBM tren ctxfeat bo khung XLS-R (zl*, j_z, F_*) va bo 40 dac trung tuyet doi; nhan nhu train_frames.frame_labels.
  dau nen  : LightGBM tren [pho khoang lang / khung noi 640 + thong ke tep 167].
Ra: .tmp_v6/cache/p3v3_dsp_<tag>.pkl {"frames": {id: (T,) f16 den tho}, "nen": {id: p}} cho tep natvi / naten goc co .wav.
CLI: python experts/P3/p3_v3/train_dsp.py --tag a [--p3nen] [--jobs 12]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
sys.path.insert(0, BASE)
sys.path.insert(0, V2)
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
FF = os.path.join(CACHE, "p3v2_ff")
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def keep_cols() -> list:
    import ctxfeat
    from feats import FCOLS
    return [k for k, n in enumerate(ctxfeat.names()) if k >= len(FCOLS) and not n.startswith(("zl", "F_", "j_z"))]


def frame_job(args):
    i, meta, real, cfg, mode = args
    import ctxfeat
    from train_frames import frame_labels
    ff = np.load(os.path.join(FF, i + ".npy"))
    X = ctxfeat.ctx_feats(ff, np.zeros((len(ff), 64), np.float32))[:, keep_cols()]
    if mode == "full":
        return i, X
    T = len(X)
    yd, yv, ign, ky = frame_labels(meta, T)
    whole = yd.all()
    step = 2 if real else 4 if whole else 3
    sel = np.zeros(T, bool)
    sel[np.random.default_rng(zlib.crc32(i.encode())).integers(0, step)::step] = True
    sel |= yd & ~whole
    sel |= ky
    sel &= ~ign
    w = np.ones(T, np.float32)
    if real:
        w[:] = 6.0 if ky.any() else 3.0
        w[ky] = 10.0
    elif yd.any() and not whole:
        w[yd] = 2.0
    return i, X[sel], yd[sel], w[sel]


def head_job(args):
    i, wav = args
    from feats import read_wav
    from feats_pause import pause_feats
    from train_heads import file_stats
    ff = np.load(os.path.join(FF, i + ".npy"))
    return i, np.r_[pause_feats(read_wav(wav), np.zeros((len(ff), 64), np.float32))[:640], file_stats(ff)].astype(np.float32)


def load_pool(with_p3nen: bool) -> list:
    """[(id, meta, real, cfg, set, wav, fold)] cho natvi / naten goc co dac trung (+ p3nen tru giu kin)."""
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    from train_frames import nhan_cu_mau_thuan
    have = {x[:-4] for x in os.listdir(FF)}
    out = []
    for s in ("natvi", "naten") + (("p3nen",) if with_p3nen else ()):
        for r in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            m = r["meta"]
            if r.get("cfg") != "goc" or r["id"] not in have or not dung_de_hoc(r) or m.get("lockbox") or nhan_cu_mau_thuan(r):
                continue
            if s == "p3nen" and m.get("giu_kin"):
                continue
            if s != "p3nen" and not (m.get("level2") is not None and (r["kind"].startswith(("nen", "giong", "doi", "nguyen", "da_ghep")))):
                continue
            out.append((r["id"], m, not m.get("level2"), r["cfg"], s, os.path.normpath(os.path.join(V4, r["wav"])), D.person_fold(m)))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--p3nen", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    import lightgbm as lgb
    from multiprocessing import Pool
    t0 = time.time()
    pool_ = load_pool(a.p3nen)
    ev = [p for p in pool_ if p[4] != "p3nen"]
    print(f"{len(pool_)} tep hoc ({sum(p[4] == 'p3nen' for p in pool_)} p3nen) · {len(ev)} tep cham", flush=True)
    with Pool(a.jobs) as pool:
        res = list(pool.imap_unordered(frame_job, [(p[0], p[1], p[2], p[3], "train") for p in pool_], chunksize=16))
    fo = {p[0]: p[6] for p in pool_}
    X = np.vstack([r[1] for r in res])
    y = np.concatenate([r[2] for r in res])
    w = np.concatenate([r[3] for r in res])
    f_ = np.concatenate([np.full(len(r[2]), fo[r[0]], np.int8) for r in res])
    del res
    print(f"khung: {X.shape} · {time.time() - t0:.0f}s", flush=True)
    prm = dict(objective="binary", learning_rate=0.06, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.5, bagging_fraction=0.7,
               bagging_freq=1, lambda_l2=2.0, num_threads=a.jobs, verbose=-1, seed=7)
    frames = {}
    for f in range(5):
        tr = f_ != f
        m = lgb.train(prm, lgb.Dataset(X[tr], y[tr].astype(np.float32), weight=w[tr]), num_boost_round=300)
        with Pool(a.jobs) as pool:
            for i, Xf in pool.imap_unordered(frame_job, [(p[0], None, None, None, "full") for p in ev if p[6] == f], chunksize=16):
                frames[i] = m.predict(Xf).astype(np.float16)
        print(f"khung fold {f} · {time.time() - t0:.0f}s", flush=True)
    del X
    with Pool(a.jobs) as pool:
        H = dict(pool.imap_unordered(head_job, [(p[0], p[5]) for p in pool_], chunksize=16))
    ids = [p[0] for p in pool_]
    XH = np.stack([H[i] for i in ids])
    real = np.array([p[2] for p in pool_])
    yn = np.array([int("02_nen_toan_cuc" in (p[1].get("level2") or [])) for p in pool_])
    loc = np.array([any(e.get("kind") == "segment" and str(e.get("level2", "")).startswith("02") for e in p[1].get("edits", [])) for p in pool_])
    hard = real & np.array([p[0].startswith("v6p3nen") or p[1].get("edits_khong_tinh") is not None for p in pool_])
    wh = np.where(real, 3.0, 1.0) * np.where(hard, 3.0, 1.0)
    fo_ = np.array([p[6] for p in pool_])
    isev = np.array([p[4] != "p3nen" for p in pool_])
    prmA = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=5.0, num_threads=a.jobs, verbose=-1, seed=5)
    nen = {}
    for f in range(5):
        tr = (fo_ != f) & ~loc
        m = lgb.train(prmA, lgb.Dataset(XH[tr], yn[tr], weight=wh[tr]), num_boost_round=800)
        te = (fo_ == f) & isev
        for i, p in zip(np.array(ids)[te], m.predict(XH[te])):
            nen[i] = float(p)
    p = os.path.join(CACHE, f"p3v3_dsp_{a.tag}.pkl")
    pickle.dump({"frames": frames, "nen": nen}, open(p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print("->", p, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
