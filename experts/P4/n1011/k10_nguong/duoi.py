# -*- coding: utf-8 -*-
"""k10_nguong Viec 1 - ai giu nguong ghep vi? CHI DOC manifest natvi / naten + OOF khung (khong nghe, khong VSS, khong lockbox).
Nguong nhu fuse9.Ctx9.th: phan vi 1 - q cua max cot ghep tren tep THAT cung ngon ngu, fold khac; dong (b) = bo nguon vss.
  python experts/P4/n1011/k10_nguong/duoi.py [--oof vft4v vft4vs1 ...] [--q 0.004] [--top 20]   (nhe: < 60 s, 1 luong)"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
DT = 0.02


def that(lang_set: str) -> dict:
    """{id: meta} tep that goc trong pham vi (loc nhu detect.load_items: bo ngoai_pham_vi / tam_loai / chinh_sach / lockbox)."""
    from v6.boundary.detect import person_fold
    out = {}
    for e in json.load(open(os.path.join(BASE, "data_labels", "v6", lang_set, "manifest.json"), encoding="utf-8")):
        m = e["meta"]
        if e["cfg"] != "goc" or m.get("level2") or m.get("ngoai_pham_vi") or m.get("tam_loai") or m.get("chinh_sach") or m.get("lockbox"):
            continue
        out[e["id"]] = {**m, "_fold": person_fold(m), "_kind": e["kind"]}
    return out


def nguong(mx: dict, fold: dict, q: float) -> dict:
    return {f: float(np.quantile([v for i, v in mx.items() if fold[i] != f], 1 - q)) for f in range(5)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", default=["vft4v", "vft4vs1", "vft4soup", "vft4w", "t2n", "fcombo_v_vbal"])
    ap.add_argument("--q", type=float, default=0.004)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    vi = {i: m for i, m in that("natvi").items() if m["source"] != "vss"}
    en = that("naten")
    oofs = {n: pickle.load(open(os.path.join(BASE, "experts", "P4", "oof", n + ".pkl"), "rb")) for n in a.oof}
    f1 = pickle.load(open(os.path.join(BASE, ".tmp_v6", "cache", "boundary_oof_fuse1.pkl"), "rb"))
    ref = a.oof[0]
    print(f"# k10 duoi tep that - q = {a.q}, OOF chinh {ref}\n")
    print(f"tep that vi (b): {len(vi)} {dict(Counter(m['source'] for m in vi.values()))}; en: {len(en)} {dict(Counter(m['source'] for m in en.values()))}\n")
    print("| OOF | nguong ghep vi f0..f4 | en f0..f4 | vi: so tep > nguong tb | top-10 vi trung voi " + ref + " |")
    print("|---|---|---|---|---|")
    mxs = {}
    for n, o in oofs.items():
        mv = {i: float(o[i][:, 0].astype(np.float32).max()) for i in vi if i in o}
        me = {i: float(o[i][:, 0].astype(np.float32).max()) for i in en if i in o}
        mxs[n] = mv
        tv, te = nguong(mv, {i: vi[i]["_fold"] for i in mv}, a.q), nguong(me, {i: en[i]["_fold"] for i in me}, a.q)
        top = set(sorted(mv, key=mv.get)[-10:])
        ov = len(top & set(sorted(mxs[ref], key=mxs[ref].get)[-10:]))
        print(f"| {n} | {' '.join(f'{tv[f]:.3f}' for f in range(5))} | {' '.join(f'{te[f]:.3f}' for f in range(5))} | "
              f"{sum(v > np.mean(list(tv.values())) for v in mv.values())} | {ov}/10 |")
    o, mv = oofs[ref], mxs[ref]
    fold = {i: vi[i]["_fold"] for i in mv}
    rank = {n: {i: r for r, i in enumerate(sorted(m, key=m.get, reverse=True))} for n, m in mxs.items()}
    print(f"\n## top {a.top} tep that vi theo max ghep {ref} (rank cac OOF khac; fuse1 cot den / voi / spl / ttsr tai dinh)\n")
    print("| # | id | nguon | fold | host | dai s | max | t dinh s (vi tri %) | rank " + "/".join(a.oof[1:]) + " | fuse1 tai dinh | max xoa | k1 snr / nguoi / bang thong / dBFS | canh bao |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r, i in enumerate(sorted(mv, key=mv.get, reverse=True)[:a.top]):
        s = o[i].astype(np.float32); t = int(s[:, 0].argmax()); m = vi[i]
        k = (m.get("k1", {}).get("kenh") or [{}])[0]
        g = f1[i][t].astype(np.float32) if i in f1 else np.full(6, np.nan)
        print(f"| {r + 1} | {i} | {m['source']} | {fold[i]} | {m['host_file']} | {len(s) * DT:.1f} | {mv[i]:.3f} | {t * DT:.2f} ({100 * t / len(s):.0f} %) | "
              f"{'/'.join(str(rank[n].get(i, '-') + 1) if i in rank[n] else '-' for n in a.oof[1:])} | {' '.join(f'{x:.2f}' for x in g[2:])} | {s[:, 1].max():.2f} | "
              f"{k.get('snr_db')} / {k.get('so_nguoi_noi')} / {k.get('bang_thong_hz')} / {k.get('am_luong_dbfs')} | {'; '.join(m.get('k1', {}).get('warnings', []))[:60]} |")
    # do nhay: dua N tep cao nhat ve 0
    print("\n## do nhay nguong vi (tb 5 fold) khi bo N tep that cao nhat cua " + ref + "\n")
    srt = sorted(mv, key=mv.get, reverse=True)
    for N in (0, 2, 5, 8, 10, 15, 20):
        mm = {i: (0.0 if i in srt[:N] else v) for i, v in mv.items()}
        print(f"N = {N}: {np.mean(list(nguong(mm, fold, a.q).values())):.3f}")
    print("\n## so tep that vi theo nguon co max > 0,8 / 0,6 (" + ref + ")\n")
    for src in sorted({m['source'] for m in vi.values()}):
        ii = [i for i in mv if vi[i]["source"] == src]
        print(f"{src}: n {len(ii)} · > 0,8 {sum(mv[i] > 0.8 for i in ii)} · > 0,6 {sum(mv[i] > 0.6 for i in ii)} · p99 {np.quantile([mv[i] for i in ii], 0.99):.3f}")


if __name__ == "__main__":
    main()
