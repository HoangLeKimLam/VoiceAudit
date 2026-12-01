# -*- coding: utf-8 -*-
"""Hàng 19 (NHAT_KY 2.64): SPKgh với cụm tối thiểu THEO TỈ LỆ (≥ q · số cửa sổ của tệp) thay vì số cửa sổ tuyệt đối.
Lý do: SPKgh tách 1 người thành 2 (bộ chọn 1 người 23/30; p1_tocdo_v1 bản gốc báo «nhiều người» 4/12).
Luật chốt TRƯỚC khi xem số: t ∈ lưới 2.56; q ∈ {0.10, 0.15, 0.20, 0.25}; RÀNG BUỘC ca 1 người đúng tối đa (mọi tệp 1 người không bị chặn trước);
trong các cấu hình qua ràng buộc chọn tổng đúng cao nhất trên p1_nguoi_v1; hoà → t lớn hơn, rồi q lớn hơn. Không ai qua → báo KHÔNG ĐẠT.
  python thu19_tyle_3011.py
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
import thu19_ghep_3011 as G  # noqa: E402
import uv_3011 as V  # noqa: E402

Q_LUOI = (0.10, 0.15, 0.20, 0.25)


def dem_tyle(Es: list, ov: float, t: float, q: float) -> int:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n, N = 1, len(Es[0])
    if N >= 2:
        Dm = sum(G._dcos(E) for E in Es) / len(Es)
        np.fill_diagonal(Dm, 0)
        lab = fcluster(linkage(squareform(Dm, checks=False), method="average"), t=t, criterion="distance")
        n = sum(c >= max(1, q * N) for c in collections.Counter(lab).values())
    return max(1, n, 2 if ov > V.SPK_OV_LB else 1)


def main() -> dict:
    R = [pickle.load(open(os.path.join(V.RES, f"q3011_sw19_{e}_1.5.pkl"), "rb")) for e in ("wes", "camzhen")]
    co1 = sum(1 for r in R[0] if r["so_nguoi"] == 1 and not r["khac"] and r["goi"])
    kq = {}
    for t in S.T_LUOI:
        for q in Q_LUOI:
            dung = collections.Counter()
            for a, b in zip(*R):
                if a["khac"] or not a["goi"]:
                    continue
                n = max(dem_tyle([a["goi"][j][0], b["goi"][j][0]], a["goi"][j][1], t, q) for j in range(len(a["goi"])))
                dung[a["ca"]] += {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[a["mong_doi"]]
            kq[f"{t}_{q}"] = dict(dung)
    qua = [k for k in kq if kq[k].get("nguoi.1_nguoi", 0) == co1]
    best = max(qua, key=lambda k: (sum(kq[k].values()), float(k.split("_")[0]), float(k.split("_")[1]))) if qua else None
    out = {"co1": co1, "so_qua_rang_buoc": len(qua), "chon": best, "dung_chon": sum(kq[best].values()) if best else None,
           "theo_ca_chon": kq.get(best), "tot_nhat_khong_rang_buoc": max(kq, key=lambda k: sum(kq[k].values())), "theo_cau_hinh": kq}
    json.dump(out, open(os.path.join(V.RES, "q3011_tyle19.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    o = main()
    print(json.dumps({k: v for k, v in o.items() if k != "theo_cau_hinh"}, ensure_ascii=False))
    k = o["tot_nhat_khong_rang_buoc"]
    print("tốt nhất không ràng buộc:", k, sum(o["theo_cau_hinh"][k].values()), o["theo_cau_hinh"][k])
