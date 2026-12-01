# -*- coding: utf-8 -*-
"""Chạy `uv_3011 quet` với thêm ứng viên hàng 19 SPKsw_<emb>_<W>_<t>_<m> (thu19_cuaso_3011), vá `_mot` lúc chạy —
uv_3011.py đang được J15 dùng nên chưa sửa tệp. Ghi JSON nhận số numpy (lỗi int64 của uv_3011.chon19).
  python chay_sw19_3011.py <p1set|bo:<bộ>|that> <uv1,uv2,...>     ví dụ: p1set k1moi,SPKsw_wes_1.5_0.75_2
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thu19_cuaso_3011 as S  # noqa: E402
import uv_3011 as V  # noqa: E402

_goc_json = json.JSONEncoder.default
json.JSONEncoder.default = lambda self, o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else _goc_json(self, o)
_goc_mot = V._mot


def _mot(p: str, k1, k1x, events):
    if not p.startswith("SPKsw_"):
        return _goc_mot(p, k1, k1x, events)
    _, emb, W, t, m = p.split("_")
    cu = k1.count_speakers

    def count_speakers(y, mask, win=0.03):
        E, ov = S.cua_so(y, mask, emb, float(W), win)
        count_speakers.last = k1.count_speakers.last = {"cua_so": len(E), "bo_vi_so_0": 0, "noi_chong": round(ov, 3)}   # cửa sổ nhiều số 0 đã bị loại ở cua_so
        return S.dem(E, ov, float(t), int(m))
    count_speakers.last = None
    k1.count_speakers = count_speakers
    return lambda: setattr(k1, "count_speakers", cu)


V._mot = _mot

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    assert json.dumps({"a": np.int64(2)}) == '{"a": 2}'
    V.quet(sys.argv[1], sys.argv[2].split(","))
