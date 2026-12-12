# -*- coding: utf-8 -*-
"""P5 · 07/12: dau "may CA TEP" bang dac trung GOP THEO TEP (thu nghiem).
Ly do: dau ca tep hien tai = phan vi 90 % cua diem khung (dau khung hoc de tim DOAN). Cong cu la kokoro ca tep chi bat 0,5 (da hoc 0,98);
natvi 8b 5/7. Hoi: mot bo phan loai CAP TEP (TB + do lech chuan theo thoi gian cua L4 / L12 PCA / whisper -> hoi quy logistic, 5 fold nguoi)
co khai quat sang cong cu la tot hon khong, va tron voi dau cu co loi khong?
Hoc: tep may CA TEP (nhan 1) vs tep khong co khung may nao (nhan 0: that, sua khong phai may, doi giong...); tep co may MOT DOAN khong hoc
(van cham). Luat duoc-hoc nhu dau khung (bo cong cu de danh, ho giu kin kokoro, VSS, lockbox); p5_sua02b / p5_codec_doan khong hoc.
Nguong = FA tren tep that natvi / naten (khong VSS) cua fold khac, cung ngon ngu (nhu thuoc: --fh 0.0025).
Ra: e3_moi/heads_gop_<luot>.pkl {"ids", "P" (N, 3)}: cot 1 = diem gop, cot 2 = TB hang (rank) cua diem gop va dau cu, cot 0 = dau cu (q90).
  .venv/bin/python experts/P5/e3_moi/ca_tep_gop.py <ten luot, vd g11s4> [--C 0.05]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import kiem_chung as KC  # noqa: E402  (nhan_khung, mav, luat duoc-hoc)
from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

FA = 0.0025


def gop(i):
    try:
        zs = [np.load(os.path.join(KC.V4, d, i + ".npy")).astype(np.float32) for d in KC.FRS]
    except Exception:                                              # noqa: BLE001
        return i, None
    T = min(len(z) for z in zs); z = np.concatenate([x[:T] for x in zs], 1)
    return i, np.concatenate([z.mean(0), z.std(0)]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--C", type=float, default=0.05); ap.add_argument("--luong", type=int, default=4)
    ap.add_argument("--w-vc", type=float, default=1.0, help="trong so mau cho tep DOI GIONG ca tep (am ban kho: natvi doi_giong_ai, vcmulti)")
    ap.add_argument("--ten", default="", help="hau to ten ra heads_gop_<luot><ten>.pkl")
    a = ap.parse_args(); t0 = time.time()
    O = pickle.load(open(os.path.join(E6D, f"oof_e6_{a.run}.pkl"), "rb")); it = json.load(open(os.path.join(E6D, f"items_e6_{a.run}.json")))
    held = set(LB.heldout_engines())
    EJ = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    HO = {k.lower(): v.get("family") for k, v in EJ.items() if isinstance(v, dict) and not k.startswith("_")}
    meta, kind, cfg = {}, {}, {}
    for i, v in D.load_items(keep=("edits", "level2", "source", "lang")).items():
        if i in it:
            meta[i] = v["meta"]; kind[i] = v["kind"]; cfg[i] = v["cfg"]
    for s in sorted({v["set"] for v in it.values()} - {"v6natvi", "v6naten", "v4"}):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in it:
                m = e["meta"]; meta[e["id"]] = m; kind[e["id"]] = e.get("kind"); cfg[e["id"]] = e.get("cfg", "goc")
                if s in KC.HOC_THEM:
                    eng = {str(n).lower() for n in LB.engines_of(m)}
                    it[e["id"]]["train"] = bool(dung_de_hoc(e) and str(m.get("source")) != "vss" and not LB.heldout_role(m) and not (eng & held)
                                                and not any(HO.get(n) in KC.GIU_HO for n in eng) and not m.get("lockbox"))
    ids = sorted(i for i in O if i in it and i in meta)
    cache = os.path.join(E6D, "gop_ca_tep.npz"); F = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); F = dict(zip(z["ids"].tolist(), z["X"]))
    can = [i for i in ids if i not in F]
    if can:
        with Pool(a.luong) as po:
            for n, (i, f) in enumerate(po.imap_unordered(gop, can, chunksize=32)):
                if f is not None:
                    F[i] = f.astype(np.float16)
                if (n + 1) % 5000 == 0:
                    print(f"  gop {n + 1}/{len(can)} {time.time() - t0:.0f}s", flush=True)
        k = sorted(F); np.savez(cache, ids=np.array(k), X=np.asarray([F[i] for i in k], np.float16))
    ids = [i for i in ids if i in F]; X = np.asarray([F[i] for i in ids], np.float32); del F
    q90 = np.array([np.quantile(KC.mav(np.asarray(O[i], np.float32)[:, 0]), 0.9) for i in ids], np.float32)
    yk = [KC.nhan_khung(meta[i], 50) for i in ids]                  # 50 khung gia: chi can biet ca tep / mot doan / khong (moc doan < 1 s van ra > 0)
    lab = np.array([1 if (y.all() and any(e.get("level2") == KC.TTS and (e.get("kind") == "global" or e.get("start") is None) for e in meta[i].get("edits", [])))
                    else -1 if any(e.get("level2") == KC.TTS for e in meta[i].get("edits", [])) else 0 for i, y in zip(ids, yk)])
    fold = np.array([it[i]["fold"] for i in ids]); st = np.array([it[i]["set"] for i in ids]); lang = np.array([it[i]["lang"] for i in ids])
    hoc = np.array([bool(it[i]["train"]) and it[i]["set"] not in KC.KHONG_HOC and it[i]["set"] not in KC.BO_QUA for i in ids]) & (lab >= 0)
    print(f"# {a.run}: {len(ids)} tep · hoc {int(hoc.sum())} (may ca tep {int((lab[hoc] == 1).sum())} · khong may {int((lab[hoc] == 0).sum())}) · {time.time() - t0:.0f}s", flush=True)
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(ids), np.float32)
    la_vc = np.array([(st[j] == "vcmulti" or kind[i] == "doi_giong_ai" or any(str(e.get("level2") or "").startswith("02_giong") for e in meta[i].get("edits", []))) and lab[j] == 0
                      for j, i in enumerate(ids)])
    sw = np.where(la_vc, a.w_vc, 1.0).astype(np.float32); print(f"  tep doi giong (am ban kho) trong tap hoc: {int((la_vc & hoc).sum())} · trong so {a.w_vc}", flush=True)
    for f in range(5):
        tr = hoc & (fold != f); te = fold == f; mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
        lr = LogisticRegression(C=a.C, max_iter=300, class_weight="balanced").fit((X[tr] - mu) / sd, lab[tr], sample_weight=sw[tr])
        p[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]; print(f"  fold {f}: hoc {int(tr.sum())} {time.time() - t0:.0f}s", flush=True)
    # hang (rank) tinh tren tep that natvi / naten de tron hai dau cung thang
    that = np.array([st[j] in ("v6natvi", "v6naten") and not meta[i].get("level2") and str(meta[i].get("source")) != "vss" for j, i in enumerate(ids)])

    def hang(x):
        ref = np.sort(x[that]); return np.searchsorted(ref, x, side="right") / len(ref)
    tron = (0.5 * (hang(p) + hang(q90))).astype(np.float32)
    # bang: nguong theo (ngon ngu, fold khac)
    def bang(s, ten):
        thr = {(lg, f): float(np.quantile(s[that & (lang == lg) & (fold != f)], 1 - FA)) for lg in ("vi", "en") for f in range(5)}
        ok = np.array([s[j] >= thr[(lang[j], fold[j])] for j in range(len(ids))]); c = defaultdict(list)
        for j, i in enumerate(ids):
            m = meta[i]; eng = {str(n).lower() for n in LB.engines_of(m)}; kenh = "goc" if cfg[i] == "goc" else "kenh"
            if lab[j] == 1:
                if st[j] in ("v6natvi", "v6naten"):
                    nh = f"natvi may ca tep ({kenh})" if st[j] == "v6natvi" else None
                elif st[j] in ("p5_xu_ly",):
                    nh = "p5_xu_ly (may + xu ly)"
                elif "vieneu" in eng:
                    nh = f"vieneu {lang[j]} ({kenh})"
                elif "styletts2" in eng:
                    nh = f"styletts2 ({kenh})"
                elif any(HO.get(n) in KC.GIU_HO for n in eng):
                    nh = f"kokoro ({kenh})"
                elif it[i]["train"]:
                    nh = f"DA HOC {lang[j]} ({kenh})"
                else:
                    nh = None
            elif lab[j] == 0:
                nh = "BN vcmulti ca tep" if (st[j] == "vcmulti" and any(e.get("kind") == "global" or e.get("start") is None for e in m.get("edits", []))) \
                    else "BN natvi doi giong AI" if (st[j] == "v6natvi" and kind[i] == "doi_giong_ai" and cfg[i] == "goc") else "BN tep that natvi/naten" if that[j] \
                    else "BN song sinh ghep that" if st[j] == "p5_ghep_that" else "BN p5_sua02b" if st[j] == "p5_sua02b" else None
            else:
                nh = None
            if nh:
                c[nh].append(ok[j])
        return {k: (float(np.mean(v)), len(v)) for k, v in c.items()}
    B = {"dau cu (q90 diem khung)": bang(q90, "cu"), "gop theo tep": bang(p, "gop"), "tron hang (cu + gop)": bang(tron, "tron")}
    cot = sorted({k for b in B.values() for k in b})
    print("\n| nhom | n | " + " | ".join(B) + " |\n|---|---|" + "---|" * len(B))
    for k in cot:
        print(f"| {k} | {B['gop theo tep'].get(k, (0, 0))[1]} | " + " | ".join(f"{b[k][0]:.3f}" if k in b else "-" for b in B.values()) + " |")
    pickle.dump({"ids": ids, "P": np.stack([q90, p, tron], 1).astype(np.float32)}, open(os.path.join(HERE, f"heads_gop_{a.run}{a.ten}.pkl"), "wb"))
    print(f"-> e3_moi/heads_gop_{a.run}{a.ten}.pkl (cot 0 = cu, 1 = gop, 2 = tron) · XONG {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
