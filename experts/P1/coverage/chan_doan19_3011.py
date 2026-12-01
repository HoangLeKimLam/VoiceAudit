# -*- coding: utf-8 -*-
"""Chẩn đoán hàng 19 trên p1_nguoi_v1 (bộ CHỌN của hàng 19, NHAT_KY 2.53; không đụng T1.x).
  luu <wes|ecapa>  : một lượt K1, lưu (đoạn một-người → nhúng, giây; tỉ lệ chồng) từng tệp → RES/q3011_cd19_<emb>.pkl
  xem <wes|ecapa>  : in phân bố số đoạn, số người đếm được theo ca, tệp bị chặn vì lý do khác
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_3011 as V  # noqa: E402


def _pkl(emb: str) -> str:
    return os.path.join(V.RES, f"q3011_cd19_{emb}.pkl")


def luu(emb: str) -> None:
    import soundfile as sf
    from vaudit.k1 import REASON
    k1 = V._chuan_bi()
    d = os.path.join(V.V6, "p1_nguoi_v1")
    cases = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    go = V.U.ap(f"SPK{emb}_0.5", k1, V.DEV)
    goc, goi, rows = k1.count_speakers, [], []
    try:
        def ghi(y, mask, win=0.03):
            goi.append(V.doan_mot_nguoi(k1, y, mask, emb, win)[:2])
            return goc(y, mask, win)
        ghi.last = None
        k1.count_speakers = ghi
        for i, c in enumerate(cases):
            n0, p = len(goi), os.path.join(d, c["file"])
            r = k1.check(p, extended=False, events=False)
            rows.append({**c, "dur": sf.info(p).duration, "goi": goi[n0:],
                         "khac": [x for x in r["reasons"] if REASON["qua_4_nguoi"] not in x]})
            if i % 25 == 0:
                print(i, len(cases), c["file"], flush=True)
    finally:
        k1.count_speakers = goc
        go()
    pickle.dump(rows, open(_pkl(emb), "wb"))
    print("đã lưu", _pkl(emb), len(rows))


def xem(emb: str, t: float) -> None:
    rows = pickle.load(open(_pkl(emb), "rb"))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["so_nguoi"]].append(r)
    print(f"# {emb}, t = {t}")
    for k in sorted(by):
        rs = by[k]
        nseg = [sum(len(o) for o, _ in r["goi"]) for r in rs]
        dem = [max(V.dem_theo_doan(o, ov, t) for o, ov in r["goi"]) if r["goi"] else 0 for r in rs]
        print(f"{k} người | n={len(rs)} | dài {np.median([r['dur'] for r in rs]):.1f} s (min {min(r['dur'] for r in rs):.1f})"
              f" | đoạn/tệp trung vị {np.median(nseg):.0f} (min {min(nseg)}, max {max(nseg)})"
              f" | trần (số đoạn ≥ số người thật) {sum(s >= k for s in nseg)}/{len(rs)}"
              f" | chặn vì lý do khác {sum(bool(r['khac']) for r in rs)}"
              f" | số người đếm: {dict(sorted(collections.Counter(dem).items()))}")
    kh = collections.Counter(x.split(':')[0] for r in rows for x in r["khac"])
    print("lý do khác:", dict(kh))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "luu":
        luu(a[1])
    elif a[0] == "xem":
        xem(a[1], float(a[2]))
    else:
        raise SystemExit(__doc__)
