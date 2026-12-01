# -*- coding: utf-8 -*-
"""Hàng 19 (NHAT_KY 2.60): SPKsw GHÉP hai bộ nhúng trên CÙNG cửa sổ (wes + camzhen): khoảng cách = trung bình khoảng cách cosine
(≡ nối hai vector đã chuẩn hoá L2). Lưới t / m / W như 2.56. Thay wes chỉ khi đúng > 129 trên p1_nguoi_v1; hoà → giữ wes (đơn giản hơn).
  python thu19_ghep_3011.py <W> [emb1] [emb2]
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
import thu19_cuaso_3011 as S  # noqa: E402
import uv_3011 as V  # noqa: E402


def _dcos(E: np.ndarray) -> np.ndarray:
    X = E / np.linalg.norm(E, axis=1, keepdims=True)
    return np.clip(1 - X @ X.T, 0, 2)


def dem_ghep(Es: list, ov: float, t: float, m: int) -> int:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = 1
    if len(Es[0]) >= 2:
        Dm = sum(_dcos(E) for E in Es) / len(Es)
        np.fill_diagonal(Dm, 0)
        lab = fcluster(linkage(squareform(Dm, checks=False), method="average"), t=t, criterion="distance")
        n = sum(c >= m for c in collections.Counter(lab).values())
    return max(1, n, 2 if ov > V.SPK_OV_LB else 1)


def quet(W: float, embs: tuple) -> dict:
    R = [pickle.load(open(os.path.join(V.RES, f"q3011_sw19_{e}_{W}.pkl"), "rb")) for e in embs]
    kq = {}
    for t in S.T_LUOI:
        for m in S.M_LUOI:
            dung = collections.Counter()
            for rows in zip(*R):
                r = rows[0]
                if r["khac"] or not r["goi"]:
                    continue
                n = max(dem_ghep([x["goi"][j][0] for x in rows], r["goi"][j][1], t, m) for j in range(len(r["goi"])))
                dung[r["ca"]] += {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[r["mong_doi"]]
            kq[f"{t}_{m}"] = dict(dung)
    best = max(kq, key=lambda k: (sum(kq[k].values()), float(k.split("_")[0]), int(k.split("_")[1])))
    out = {"emb": "+".join(embs), "W": W, "chon": best, "dung_chon": sum(kq[best].values()), "theo_ca_chon": kq[best], "theo_cau_hinh": kq}
    json.dump(out, open(os.path.join(V.RES, f"q3011_ghep19_{'+'.join(embs)}_{W}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def selftest() -> None:
    a, b = np.eye(4)[0], np.eye(4)[1]
    E = np.array([a, a + 0.01, b, b + 0.01])
    assert dem_ghep([E, E], 0.0, 0.3, 1) == 2 and dem_ghep([E, E], 0.0, 0.3, 1) == S.dem(E, 0.0, 0.3, 1)
    print("thu19_ghep selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        embs = tuple(sys.argv[2:4]) if len(sys.argv) > 3 else ("wes", "camzhen")
        o = quet(float(sys.argv[1]), embs)
        print(json.dumps({k: v for k, v in o.items() if k != "theo_cau_hinh"}, ensure_ascii=False))
