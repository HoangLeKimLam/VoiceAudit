# -*- coding: utf-8 -*-
"""P5 · e1m_v1 — dau hieu co so cho ho so (P1, K9) cua mot dong 03_chen_giong_may.

signs(scores, row, lang) -> list[dict]; moi dau hieu:
  {"ma", "ten", "gia_tri", "don_vi", "phan_vi_kho_that", "giai_thich"}
  phan_vi_kho_that = % tep THAT (goc, OOF, cung ngon ngu) co gia tri <= gia tri nay (99,9 = cao hon gan moi tep that).
Dau vao: scores = ttsr (T,) cua score.py (20 ms / khung); row = dong H4 {kind: segment | global, start, end, ...}; lang 'vi' | 'en'.
Kho phan vi: weights/real_bank.json (tao bang hoc_cuoi.py tu diem OOF tren tep that; khong lay tep cua kho khoa).
  S1 dinh_diem   diem giong may cao nhat trong vung (doan) / phan vi 90 % ca tep (ca tep)
  S2 do_dai_cao  so giay lien tuc diem >= nguong tham chieu (phan vi 99,75 % dinh diem tep that) trong vung / ca tep
  S3 tuong_phan  (doan) trung binh diem trong vung - trung binh phan con lai cua tep; (ca tep) trung binh ca tep"""
from __future__ import annotations

import bisect
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.02
_BANK = None


def bank(path: str | None = None) -> dict:
    global _BANK
    if _BANK is None or path:
        with open(path or os.path.join(HERE, "weights", "real_bank.json"), encoding="utf-8") as f:
            _BANK = json.load(f)
    return _BANK


def percentile(lang: str, key: str, v: float) -> float:
    b = bank()
    xs = b.get(lang, b[next(iter(b))]).get(key, [])
    return round(100.0 * bisect.bisect_right(xs, v) / max(len(xs), 1), 1)


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def raw_signs(scores: np.ndarray, row: dict, ref_thr: float) -> dict:
    s = np.asarray(scores, np.float32)
    if row.get("kind") == "global" or row.get("start") is None:
        return {"dinh_diem": float(np.quantile(s, 0.9)) if len(s) else 0.0, "do_dai_cao": longest_run(s >= ref_thr) * DT,
                "tuong_phan": float(s.mean()) if len(s) else 0.0}
    a, b = int(row["start"] / DT), max(int(row["start"] / DT) + 1, int(np.ceil(row["end"] / DT)))
    seg, rest = s[a:b], np.r_[s[:a], s[b:]]
    return {"dinh_diem": float(seg.max()) if len(seg) else 0.0, "do_dai_cao": longest_run(seg >= ref_thr) * DT,
            "tuong_phan": float(seg.mean() - (rest.mean() if len(rest) else 0.0)) if len(seg) else 0.0}


TEN = {"dinh_diem": ("Điểm giọng máy cao nhất", ""), "do_dai_cao": ("Thời lượng liên tục ở mức giọng máy", "s"),
       "tuong_phan": ("Chênh điểm giọng máy so với phần còn lại của tệp", "")}
GIAI = {"dinh_diem": "càng gần 1 càng giống giọng máy; so với kho tệp thật cùng ngôn ngữ",
        "do_dai_cao": "giọng thật hiếm khi giữ điểm cao liên tục quá vài phần mười giây",
        "tuong_phan": "đoạn chèn bằng giọng máy khác hẳn phần lời thật xung quanh"}


def signs(scores, row: dict, lang: str = "vi") -> list:
    g = "ca_tep" if row.get("kind") == "global" or row.get("start") is None else "doan"
    ref = bank().get(lang, {}).get("nguong_tham_chieu", 0.9)
    out = []
    for k, v in raw_signs(scores, row, ref).items():
        ten, dv = TEN[k]
        out.append({"ma": f"p5_{k}", "ten": ten, "gia_tri": round(v, 3), "don_vi": dv,
                    "phan_vi_kho_that": percentile(lang, f"{g}:{k}", v), "giai_thich": GIAI[k]})
    return out
