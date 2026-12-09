# -*- coding: utf-8 -*-
"""P3 v3 — hoc lai dau CA TEP (nen, giong) co / khong co bo P3 moi (p3nen, p3giong, p3vc), 5 fold THEO NGUOI NOI.

  B  : LR tren vector gop XLS-R 6144 (natvi / naten / benign: gop cua P0; bo moi: gop dung lai + hieu chinh tung chieu, xlsr_tai_tao.py)
  A2 : LightGBM tren [pho khoang lang / khung noi 896 (feats_pause, khung XLS-R cua P0 hoac dung lai) + thong ke tep 167]
Nhan: nen = 02_nen_toan_cuc; giong = 02_giong_toan_cuc. Tep chi sua CUC BO khong dung cho dau. Bo moi: tru tep cong cu giu kin (chi cham),
tam_loai bo. Trong so nhu train_heads (tep that x3, am cung x3, bien the app x0,5).
Ra: .tmp_v6/cache/p3v3_heads_<tag>.pkl {"ids", "A2": (N, 2), "B": (N, 2), "fold", "set"} OOF cho MOI tep (ke ca bo moi).
CLI: python experts/P3/p3_v3/train_heads_v3.py --tag x [--extra] [--jobs 10]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
sys.path.insert(0, BASE)
sys.path.insert(0, V2)
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
EXTRA = ("p3nen", "p3giong", "p3vc")


def pooled_path(i: str) -> str:
    p = os.path.join(V4, "xlsr_pooled", i + ".npy")
    return p if os.path.exists(p) else os.path.join(CACHE, "p3v3_xlsr", "pooled", i + ".npy")


def feat_job(args):
    i, wav = args
    from feats import read_wav
    from feats_pause import pause_feats
    from train_frames import FF, zpath
    from train_heads import file_stats
    ff = np.load(os.path.join(FF, i + ".npy"))
    return i, np.r_[pause_feats(read_wav(wav), np.load(zpath(i))), file_stats(ff)].astype(np.float32)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    import lightgbm as lgb
    from multiprocessing import Pool
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_frames import FF, nhan_cu_mau_thuan, zpath
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    t0 = time.time()
    items = D.load_items()
    rows = []                                                   # (id, set, meta, fold, real, cfg, wav, held)
    wav = {}
    for s in ("natvi", "naten", "benign") + EXTRA:
        for r in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            i = r["id"]
            if s in EXTRA:
                ok = dung_de_hoc(r) and os.path.exists(os.path.join(FF, i + ".npy")) and os.path.exists(zpath(i)) and os.path.exists(pooled_path(i))
                if ok:
                    rows.append((i, s, r["meta"], D.person_fold(r["meta"]), not r["meta"].get("level2"), "goc", bool(r["meta"].get("giu_kin"))))
            else:
                it = items.get(i)
                if it is None or nhan_cu_mau_thuan(it) or not os.path.exists(os.path.join(FF, i + ".npy")) or not os.path.exists(pooled_path(i)):
                    continue
                rows.append((i, it["set"], it["meta"], it["fold"], it["real"], it["cfg"], False))
            wav[i] = os.path.normpath(os.path.join(V4, r["wav"]))
    ids = [x[0] for x in rows]
    print(f"{len(ids)} tep ({sum(x[1] in EXTRA for x in rows)} bo moi) · {time.time() - t0:.0f}s", flush=True)
    with Pool(a.jobs) as pool:
        F = dict(pool.imap_unordered(feat_job, [(i, wav[i]) for i in ids], chunksize=16))
    XS = np.stack([F[i] for i in ids])
    XP = np.nan_to_num(np.stack([np.load(pooled_path(i)).astype(np.float32) for i in ids]))
    st = np.array([x[1] for x in rows])
    fo = np.array([x[3] for x in rows])
    real = np.array([x[4] for x in rows])
    goc = np.array([x[5] == "goc" for x in rows])
    held = np.array([x[6] for x in rows])
    l2 = [set(x[2].get("level2") or []) for x in rows]
    Y = np.array([[int("02_nen_toan_cuc" in s_), int("02_giong_toan_cuc" in s_)] for s_ in l2])
    loc = np.array([any(e.get("kind") == "segment" and str(e.get("level2", "")).startswith("02") for e in x[2].get("edits", [])) for x in rows])
    hard = real & np.array([bool(x[1] in ("v6benign",) + EXTRA or x[2].get("edits_khong_tinh")) for x in rows])
    w = np.where(real, 3.0, 1.0) * np.where(hard, 3.0, 1.0) * np.where(goc, 1.0, 0.5)
    usable = ~loc & (~np.isin(st, EXTRA) if not a.extra else np.ones(len(ids), bool)) & ~held
    A2, B = np.zeros((len(ids), 2)), np.zeros((len(ids), 2))
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=5.0, num_threads=a.jobs, verbose=-1, seed=5)
    for k in range(2):
        for f in range(5):
            tr, te = usable & (fo != f), fo == f
            A2[te, k] = lgb.train(prm, lgb.Dataset(XS[tr], Y[tr, k], weight=w[tr]), num_boost_round=800).predict(XS[te])
            sc = StandardScaler().fit(XP[tr])
            B[te, k] = LogisticRegression(C=0.005, max_iter=600).fit(sc.transform(XP[tr]), Y[tr, k], sample_weight=w[tr]).predict_proba(
                sc.transform(XP[te]))[:, 1]
        print(f"dau {k} xong · {time.time() - t0:.0f}s", flush=True)
    p = os.path.join(CACHE, f"p3v3_heads_{a.tag}.pkl")
    pickle.dump({"ids": ids, "A2": A2.astype(np.float32), "B": B.astype(np.float32), "fold": fo, "set": st}, open(p, "wb"))
    print("->", p)


if __name__ == "__main__":
    main()
