# -*- coding: utf-8 -*-
"""Do tren bo cap doi chung khu on `p3nen` (experts/P3/sinh/sinh_doi_chung_nen.py), OOF 5 fold THEO NGUOI NOI (person_fold(meta)),
chi dac trung VAT LY tu .wav (khung XLS-R / fuse1 chua co cho tep moi — BAO_CAO_2211 muc 4).

  Ca tep  : LightGBM tren [pho khoang lang / khung noi 640 (feats_pause, phan pho) + thong ke tep 167 (train_heads.file_stats)].
            Duong = 02_nen_toan_cuc (khu on + khu vang) cong cu DA THAY; am = 01 (B "dieu kien ghi", WebRTC 0-2 ca tep). Tep cong cu GIU KIN
            khong bao gio vao tap hoc — chi cham.
  Mot doan: LightGBM khung tren ctxfeat (khung XLS-R thay bang 0), nhan khung trong doan; am = B, WebRTC 0-2 (ca tep + mot doan); diem tep =
            max cua diem da mo 21 khung (dung luat giai ma he thong: doan >= 0,4 s).
  Nguong  : nhu he thong — phan vi 1 - q cua diem tep AM cung ngon ngu o fold KHAC (q = 0,25 % ca tep, 0,5 % mot doan).
Ra: TPR theo cong cu / muc NS / da thay - giu kin (KTC Wilson), vu oan tren tep am giu ra, AUC cap NS3 vs NS2 cung ban goc.
CLI: python experts/P3/p3_v3/do_p3nen.py [--manifest data_labels/v6/p3nen/manifest.json] [--jobs 12] [--out .tmp_v6/results/p3nen_do.md]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
sys.path.insert(0, BASE)
sys.path.insert(0, V2)
import numpy as np  # noqa: E402

V4 = os.path.join(BASE, "data_labels", "realistic_v4")
FF = os.path.join(BASE, ".tmp_v6", "cache", "p3v2_ff")


def person_fold(meta: dict) -> int:
    from v6.boundary import detect as D
    return D.person_fold(meta)


def tool_key(r: dict) -> tuple:
    """(nhan 01/02, loai ca tep / doan / goc, cong cu, muc NS, giu kin) cua ban ghi (ham thuan)."""
    m = r["meta"]
    eds = m.get("edits") or []
    ekt = m.get("edits_khong_tinh") or []
    e = (eds or ekt or [{}])[0]
    lab = "02" if eds else "01"
    sc = "goc" if r["kind"] == "nguyen_ban_dk" else ("doan" if e.get("kind") == "segment" else "ca_tep")
    return lab, sc, str(e.get("tool_group") or "-"), e.get("ns_level"), bool(m.get("giu_kin"))


def file_job(args):
    i, wav = args
    from feats import n_frames, read_wav
    from feats_pause import pause_feats
    from train_heads import file_stats
    x = read_wav(wav)
    ff = np.load(os.path.join(FF, i + ".npy"))
    pz = pause_feats(x, np.zeros((len(ff), 64), np.float32))[:640]
    return i, np.r_[pz, file_stats(ff)].astype(np.float32)


def frame_job(args):
    i, segs, sample = args
    import ctxfeat
    ff = np.load(os.path.join(FF, i + ".npy"))
    X = ctxfeat.ctx_feats(ff, np.zeros((len(ff), 64), np.float32))
    keep = [k for k, n in enumerate(ctxfeat.names()) if not n.startswith(("zl", "F_", "j_z"))]
    X = X[:, keep]
    T = len(X)
    t = (np.arange(T) + 0.5) * 0.02
    y = np.zeros(T, bool)
    ign = np.zeros(T, bool)
    for a, b in segs:
        y |= (t >= a) & (t <= b)
        ign |= (np.abs(t - a) <= 0.04) | (np.abs(t - b) <= 0.04)
    if not sample:
        return i, X
    sel = np.zeros(T, bool)
    sel[np.random.default_rng(zlib.crc32(i.encode())).integers(0, 3)::3] = True
    sel |= y
    sel &= ~ign
    return i, X[sel], y[sel]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def thresholds(score: np.ndarray, neg: np.ndarray, lang: np.ndarray, fold: np.ndarray, q: float) -> np.ndarray:
    """Nguong tung tep = phan vi 1 - q cua diem tep am cung ngon ngu fold khac (ham thuan)."""
    th = np.zeros(len(score))
    for lg in np.unique(lang):
        for f in range(5):
            r = neg & (lang == lg) & (fold != f)
            te = (lang == lg) & (fold == f)
            th[te] = np.quantile(score[r], 1 - q) if r.sum() else np.inf
    return th


def table(keys: list, hit: np.ndarray, lang: np.ndarray, mask: np.ndarray, title: str) -> list:
    L = [f"### {title}", "", "| ngon ngu | nhan | pham vi | cong cu | muc NS | giu kin | n | ti le bao 02 | KTC 95 % |", "|---|---|---|---|---|---|---|---|---|"]
    g = defaultdict(lambda: [0, 0])
    for k, h, lg, m in zip(keys, hit, lang, mask):
        if m:
            g[(lg,) + k][0] += int(h)
            g[(lg,) + k][1] += 1
    for k, (a, n) in sorted(g.items(), key=lambda t: str(t[0])):
        lo, hi = wilson(a, n)
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4] if k[4] is not None else '-'} | {'co' if k[5] else ''} | {n} | {a / n:.2f} | {lo:.2f}-{hi:.2f} |")
    return L + [""]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=os.path.join(BASE, "data_labels", "v6", "p3nen", "manifest.json"))
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(BASE, ".tmp_v6", "results", "p3nen_do.md"))
    a = ap.parse_args()
    import lightgbm as lgb
    from multiprocessing import Pool
    from post import post
    from v6.data.kiem_bo import dung_de_hoc
    t0 = time.time()
    recs = [r for r in json.load(open(a.manifest, encoding="utf-8")) if dung_de_hoc(r) and os.path.exists(os.path.join(FF, r["id"] + ".npy"))]
    ids = [r["id"] for r in recs]
    K = [tool_key(r) for r in recs]
    lang = np.array([r["meta"]["lang"] for r in recs])
    fold = np.array([person_fold(r["meta"]) for r in recs])
    lab02 = np.array([k[0] == "02" for k in K])
    held = np.array([k[4] for k in K])
    scope = np.array([k[1] for k in K])
    print(f"{len(recs)} ban ghi co dac trung · {time.time() - t0:.0f}s", flush=True)
    L = [f"# Do tren `p3nen` (OOF 5 fold theo nguoi noi, chi dac trung vat ly) — {time.strftime('%d/%m/%Y')}", "",
         f"{len(recs)} ban ghi · nguong nhu he thong: phan vi diem tep AM (01) cung ngon ngu, fold khac.", ""]
    wav = {r["id"]: os.path.normpath(os.path.join(V4, r["wav"])) for r in recs}
    # ---------- ca tep
    with Pool(a.jobs) as pool:
        XF = dict(pool.imap_unordered(file_job, [(i, wav[i]) for i in ids], chunksize=8))
    X = np.stack([XF[i] for i in ids])
    use = scope != "doan"
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.3, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=5.0, num_threads=a.jobs, verbose=-1, seed=5)
    s = np.zeros(len(ids))
    for f in range(5):
        tr = use & (fold != f) & ~held
        m = lgb.train(prm, lgb.Dataset(X[tr], lab02[tr].astype(float)), num_boost_round=600)
        s[fold == f] = m.predict(X[fold == f])
    neg = use & ~lab02
    th = thresholds(s, neg, lang, fold, 0.0025)
    hit = s >= th
    L += table(K, hit, lang, use, "Ca tep — ti le bi bao 02 o nguong vu oan 0,25 % (am = B + WebRTC 0-2 ca tep)")
    from evalp3 import auc
    pair = defaultdict(dict)
    for i, k, v in zip(ids, K, s):
        if k[1] == "ca_tep" and k[2] == "webrtc":
            pair[recs[ids.index(i)]["src"]][k[3]] = v
    for lg in ("vi", "en"):
        src_lang = {r["src"]: r["meta"]["lang"] for r in recs}
        p3 = [d[3] for sname, d in pair.items() if 3 in d and 2 in d and src_lang[sname] == lg]
        p2 = [d[2] for sname, d in pair.items() if 3 in d and 2 in d and src_lang[sname] == lg]
        win = np.mean([a_ > b_ for a_, b_ in zip(p3, p2)]) if p3 else float("nan")
        L.append(f"- {lg}: AUC NS3 vs NS2 (ca tep) {auc(p3, p2):.3f}; NS3 > NS2 tren CUNG ban goc {win:.0%} ({len(p3)} cap)")
    for lg in ("vi", "en"):
        pos_seen = use & lab02 & ~held & (lang == lg)
        pos_held = use & lab02 & held & (lang == lg)
        L.append(f"- {lg}: AUC 02 da thay vs 01 {auc(s[pos_seen], s[neg & (lang == lg)]):.3f} · 02 giu kin vs 01 {auc(s[pos_held], s[neg & (lang == lg)]):.3f} · "
                 f"TPR da thay {hit[pos_seen].mean():.2f} / giu kin {hit[pos_held].mean():.2f} (tut {100 * (hit[pos_seen].mean() - hit[pos_held].mean()):.0f} diem)")
    L.append("")
    print(f"ca tep xong · {time.time() - t0:.0f}s", flush=True)
    # ---------- mot doan
    segs = {r["id"]: [(e["start"], e["end"]) for e in (r["meta"].get("edits") or []) if e.get("kind") == "segment"] for r in recs}
    with Pool(a.jobs) as pool:
        res = list(pool.imap_unordered(frame_job, [(i, segs[i], True) for i in ids], chunksize=8))
    rows = {i: (x, y) for i, x, y in res}
    FT = {}
    prm2 = dict(objective="binary", learning_rate=0.06, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.7,
                bagging_freq=1, lambda_l2=2.0, num_threads=a.jobs, verbose=-1, seed=7)
    trm = (scope == "goc") | (scope == "doan") | ((scope == "ca_tep") & ~lab02)
    idx = {i: n for n, i in enumerate(ids)}
    for f in range(5):
        tr_ids = [i for i in ids if fold[idx[i]] != f and trm[idx[i]] and not held[idx[i]]]
        Xt = np.vstack([rows[i][0] for i in tr_ids])
        yt = np.concatenate([rows[i][1] & lab02[idx[i]] for i in tr_ids])
        wt = np.concatenate([np.where(lab02[idx[i]], 1.0, 3.0) * np.ones(len(rows[i][1])) for i in tr_ids])
        m = lgb.train(prm2, lgb.Dataset(Xt, yt.astype(float), weight=wt), num_boost_round=300)
        te = [i for i in ids if fold[idx[i]] == f and trm[idx[i]]]
        with Pool(a.jobs) as pool:
            for i, Xf in pool.imap_unordered(frame_job, [(i, segs[i], False) for i in te], chunksize=8):
                FT[i] = float(post(m.predict(Xf).astype(np.float32), 9, 9, 21).max())
        print(f"doan fold {f} xong · {time.time() - t0:.0f}s", flush=True)
    s2 = np.array([FT.get(i, np.nan) for i in ids])
    m2 = trm & ~np.isnan(s2)
    neg2 = m2 & ~lab02
    th2 = thresholds(np.nan_to_num(s2, nan=-1), neg2, lang, fold, 0.005)
    hit2 = np.nan_to_num(s2, nan=-1) >= th2
    L += table(K, hit2, lang, m2, "Mot doan — ti le bi bao (co doan >= 0,4 s vuot nguong) o vu oan 0,5 % (am = B + WebRTC 0-2 ca tep / mot doan)")
    for lg in ("vi", "en"):
        ps = m2 & lab02 & (scope == "doan") & ~held & (lang == lg)
        ph = m2 & lab02 & (scope == "doan") & held & (lang == lg)
        L.append(f"- {lg}: doan 02 da thay TPR {hit2[ps].mean():.2f} (n {ps.sum()}) · giu kin {hit2[ph].mean():.2f} (n {ph.sum()}) · "
                 f"AUC da thay vs am {auc(s2[ps], s2[neg2 & (lang == lg)]):.3f}")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("->", a.out, f"{time.time() - t0:.0f}s")


def selftest() -> None:
    r = {"kind": "nen_toan_cuc", "meta": {"edits": [], "edits_khong_tinh": [{"kind": "global", "tool_group": "webrtc", "ns_level": 2}]}}
    assert tool_key(r) == ("01", "ca_tep", "webrtc", 2, False)
    r2 = {"kind": "nen_cuc_bo", "meta": {"giu_kin": True, "edits": [{"kind": "segment", "tool_group": "anlmdn"}]}}
    assert tool_key(r2) == ("02", "doan", "anlmdn", None, True)
    th = thresholds(np.array([0.1, 0.2, 0.9, 0.3]), np.array([True, True, False, True]), np.array(["vi"] * 4), np.array([0, 1, 0, 2]), 0.5)
    assert th[0] == np.quantile([0.2, 0.3], 0.5)
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    print("do_p3nen selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
