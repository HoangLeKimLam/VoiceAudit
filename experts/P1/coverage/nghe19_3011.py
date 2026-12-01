# -*- coding: utf-8 -*-
"""Dựng danh sách nghe mù hàng 19 cho Gemini (NHAT_KY 2.62): tệp p1_nguoi_v1 SPKgh (mô phỏng, cấu hình chọn 1.5 / 0.75 / 1) đếm SAI
+ cùng số tệp đếm ĐÚNG làm đối chứng (cùng số người thật, seed 3011), xáo thứ tự. CHÉP (không chuyển) sang gemini/nghe19_3011/n###.wav.
Khoá (tệp gốc, nhóm sai / đối chứng) ở .tmp_v6/results/nghe19_khoa_3011.json — không đặt trong gemini/ để Gemini nghe mù.
Kiểm danh sách TRƯỚC khi chép (bài học 24/11).
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import random
import shutil
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thu19_ghep_3011 as G  # noqa: E402
import uv_3011 as V  # noqa: E402

GEM = r"F:\CODING\Voiceaudit_ai002\gemini"
D = os.path.join(V.V6, "p1_nguoi_v1")


def main() -> None:
    R = [pickle.load(open(os.path.join(V.RES, f"q3011_sw19_{e}_1.5.pkl"), "rb")) for e in ("wes", "camzhen")]
    sai, dung = [], []
    for a, b in zip(*R):
        if a["khac"] or not a["goi"]:
            continue
        n = max(G.dem_ghep([a["goi"][j][0], b["goi"][j][0]], a["goi"][j][1], 0.75, 1) for j in range(len(a["goi"])))
        ok = {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[a["mong_doi"]]
        (dung if ok else sai).append((a["file"], a["so_nguoi"], n))
    rng = random.Random(3011)
    doi = []
    for f, k, _ in sai:
        cand = [x for x in dung if x[1] == k and x not in doi] or [x for x in dung if x not in doi]
        doi.append(rng.choice(cand))
    ds = [(f, "sai", k, n) for f, k, n in sai] + [(f, "doi_chung", k, n) for f, k, n in doi]
    rng.shuffle(ds)
    assert len({f for f, *_ in ds}) == len(ds), "trùng tệp trong danh sách"
    assert all(os.path.exists(os.path.join(D, f)) for f, *_ in ds)
    out = os.path.join(GEM, "nghe19_3011")
    assert not os.path.exists(out), f"đã có {out}; không ghi đè"
    print(f"sai {len(sai)} · đối chứng {len(doi)} · tổng {len(ds)}")
    os.makedirs(out)
    khoa, rows = [], []
    for i, (f, nhom, k, n) in enumerate(ds, 1):
        ten = f"n{i:03d}.wav"
        shutil.copy2(os.path.join(D, f), os.path.join(out, ten))
        rows.append({"stt": i, "tep": f"gemini/nghe19_3011/{ten}", "giay": round(sf.info(os.path.join(D, f)).duration, 1)})
        khoa.append({"stt": i, "tep": ten, "goc": f, "nhom": nhom, "so_nguoi_nhan": k, "spkgh_dem": n})
    with open(os.path.join(GEM, "DS_NGHE19_3011.csv"), "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["stt", "tep", "giay"])
        w.writeheader()
        w.writerows(rows)
    json.dump(khoa, open(os.path.join(V.RES, "nghe19_khoa_3011.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã chép", len(rows), "tệp; khoá ở", os.path.join(V.RES, "nghe19_khoa_3011.json"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
