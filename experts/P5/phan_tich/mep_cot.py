# -*- coding: utf-8 -*-
"""P5 · Dua tinh chinh MEP kieu TRE (hysteresis, chon tren bo P5 bang mep.py) vao COT diem khung nop theo H3 (02/12).
Cot moi = mav25 (nhu lam_muot); voi moi vung LOI (mav25 >= nguong fold) vung mep lien thong (mav_k >= A x nguong) duoc nang len
max(mav25, dinh cua loi). Moi gia tri nang <= diem lon nhat cua chinh tep -> diem lon nhat tep (va nguong ngan sach cua ghep_thu) khong doi,
nen cat cot moi o nguong cu ra dung vung tre. Nguong fold = phan vi (1 - FA) diem lon nhat tep that tu nhien natvi / naten fold khac.
Ra: experts/P5/e3_moi/oof_e3m_<ra>.pkl + heads_e3m_<ra>.pkl (chep dau ca tep tu --dau).
  .venv/bin/python experts/P5/phan_tich/mep_cot.py <tag_oof_e3> <ra> [--k 5] [--A 0.5] [--dau e6v] [--fa 0.0025]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from scipy.ndimage import minimum_filter1d  # noqa: E402

from mep import mav, vung  # noqa: E402

E3 = os.path.join(os.path.dirname(HERE), "e3_moi")


def nang(q: np.ndarray, p: np.ndarray, t: float, k: int, A: float, min_khung: int = 20, max_khung: int = 400) -> np.ndarray:
    """Cot tre (ham thuan): q = mav25, p = diem tho, t = nguong uoc luong.
    02/12 (ban 3): vung mep (lien thong cua q >= t hoac mav_k(p) >= A t) duoc nang len muc DUY TRI sp = lon nhat qua cac cua so 0,4 s
    cua (nho nhat q trong cua so). Voi MOI nguong T: vung co sp >= T da co phat hien >= 0,4 s tu truoc (chi doi mep); sp < T -> khong
    khung nao moi vuot T (khong tao phat hien moi). Vung > 8 s giu nguyen (bo giai ma loai doan > 8 s)."""
    loi = q >= t; mep = mav(p, k) >= A * t
    out = q.copy()
    for a, b in vung(loi | mep, 1):
        if b - a < min_khung or b - a > max_khung or not loi[a:b].any():
            continue
        sp = float(minimum_filter1d(q[a:b], min_khung, mode="nearest")[min_khung // 2: b - a - (min_khung - 1 - min_khung // 2)].max())
        out[a:b] = np.maximum(q[a:b], sp)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("ra"); ap.add_argument("--k", type=int, default=5); ap.add_argument("--A", type=float, default=0.5)
    ap.add_argument("--dau", default="", help="lay heads_e3m_<dau>.pkl lam dau ca tep (mac dinh: cua tag)")
    ap.add_argument("--fa", type=float, default=0.0025)
    ap.add_argument("--mep", default="", help="lay diem tho cho MEP tu oof_e3_<mep>.pkl (vd lai_v: E7 cho mep sac hon) - phat hien van tu <tag>")
    ap.add_argument("--items", default=os.path.join(BASE, "experts/P5/e6_l4/items_e6_sach.json"))
    a = ap.parse_args()
    O = pickle.load(open(os.path.join(E3, f"oof_e3_{a.tag}.pkl"), "rb")); it = json.load(open(a.items))
    lv = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            lv[e["id"]] = bool(e["meta"].get("level2"))
    Q = {i: mav(p[:, 0].astype(np.float32), 25) for i, p in O.items()}
    real = collections.defaultdict(list)
    for i, q in Q.items():
        if i in it and i in lv and not lv[i]:
            real[(it[i]["lang"], it[i]["fold"])].append(q.max())
    thr = {(lg, g): float(np.quantile(sum((x for (l2, h), x in real.items() if l2 == lg and h != g), []), 1 - a.fa))
           for lg in ("vi", "en") for g in range(5)}
    P = pickle.load(open(os.path.join(E3, f"oof_e3_{a.mep}.pkl"), "rb")) if a.mep else O
    out, n = {}, 0
    for i, p in O.items():
        if a.mep:
            if i not in P:
                out[i] = Q[i][:, None].astype(np.float16); continue
            p = P[i][: len(p)] if len(P[i]) >= len(p) else np.vstack([P[i], np.repeat(P[i][-1:], len(p) - len(P[i]), 0)])
        q = Q[i]
        if i in it:
            z = nang(q, p[:, 0].astype(np.float64), thr[(it[i]["lang"], it[i]["fold"])], a.k, a.A); n += int((z != q).any()); q = z
        out[i] = q[:, None].astype(np.float16)
    pickle.dump(out, open(os.path.join(E3, f"oof_e3m_{a.ra}.pkl"), "wb"))
    shutil.copy(os.path.join(E3, f"heads_e3m_{a.dau or a.tag}.pkl"), os.path.join(E3, f"heads_e3m_{a.ra}.pkl"))
    print(a.ra, len(out), "tep ·", n, "tep co mep duoc noi · nguong", {k: round(v, 3) for k, v in thr.items()})


if __name__ == "__main__":
    main()
