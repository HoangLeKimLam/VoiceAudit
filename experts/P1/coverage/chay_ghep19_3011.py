# -*- coding: utf-8 -*-
"""Chạy `uv_3011 quet` với ứng viên hàng 19 SPKgh_<W>_<t>_<m> = SPKsw ghép wes + camzhen trên cùng cửa sổ (thu19_ghep_3011, NHAT_KY 2.60).
Vá `_mot` lúc chạy (chồng lên chay_sw19_3011), không sửa uv_3011.py (J15 đang dùng).
  python chay_ghep19_3011.py <p1set|bo:<bộ>|that> <uv1,uv2,...>     ví dụ: p1set k1moi,SPKgh_1.5_0.75_1
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chay_sw19_3011 as R  # noqa: E402  (vá JSON numpy + SPKsw)
import thu19_cuaso_3011 as S  # noqa: E402
import thu19_ghep_3011 as G  # noqa: E402
import uv_3011 as V  # noqa: E402

EMBS = ("wes", "camzhen")
_truoc = V._mot


def cua_so2(y, k1, W: float, embs=EMBS) -> tuple:
    """SPKgh2 (NHAT_KY 2.66, sửa theo rà mã Gemini B1): như S.cua_so nhưng (1) khung seg theo tỉ lệ SEG_N / SEG_W (không phải 270),
    (2) cổng cắt đỉnh S1b của K1 (tệp có > SPK_CLIP_GATE mẫu cắt đỉnh → bỏ cửa sổ chứa cắt đỉnh), (3) cửa sổ có ≥ SPK_ZERO_SHARE mẫu số 0
    bị bỏ VÀ đếm vào bo_vi_so_0 như K1. Trả ([E theo từng bộ nhúng], tỉ lệ chồng, số cửa sổ bỏ vì số 0)."""
    y = np.asarray(y, np.float32)
    cls = V.seg_logits(y).argmax(-1).ravel()
    fi = lambda s: int(s * V.SEG_N // V.SEG_W)  # noqa: E731
    cm = k1.clip_mask(y)
    cat = cm.mean() > k1.SPK_CLIP_GATE
    n, Es, nz = int(W * 16000), [[] for _ in embs], 0
    for s in range(0, len(y) - n + 1, n // 2):
        o, g = cls[fi(s):fi(s + n)], y[s:s + n]
        if len(o) == 0 or ((o >= 1) & (o <= 3)).mean() < 0.5 or (o >= 4).mean() > 0.10 or (cat and cm[s:s + n].any()):
            continue
        if np.mean(np.abs(g) < 3e-5) >= k1.SPK_ZERO_SHARE:
            nz += 1
            continue
        for E, e in zip(Es, embs):
            E.append(V._nhung(e).embed_utterance(g))
    tot = cls[:fi(len(y)) + 1]
    return [np.array(E) for E in Es], float((tot >= 4).sum() / max(1, (tot > 0).sum())), nz


def _mot(p: str, k1, k1x, events):
    if p.startswith("SPKgh2_"):
        _, W, t, m = p.split("_")
        cu = k1.count_speakers

        def count_speakers(y, mask, win=0.03):
            Es, ov, nz = cua_so2(y, k1, float(W))
            count_speakers.last = k1.count_speakers.last = {"cua_so": len(Es[0]) + nz, "bo_vi_so_0": nz, "noi_chong": round(ov, 3)}
            return G.dem_ghep(Es, ov, float(t), int(m))
        count_speakers.last = None
        k1.count_speakers = count_speakers
        return lambda: setattr(k1, "count_speakers", cu)
    if not p.startswith("SPKgh_"):
        return _truoc(p, k1, k1x, events)
    _, W, t, m = p.split("_")
    cu = k1.count_speakers

    def count_speakers(y, mask, win=0.03):
        rs = [S.cua_so(y, mask, e, float(W), win) for e in EMBS]
        assert len({len(E) for E, _ in rs}) == 1, "hai bộ nhúng khác số cửa sổ"
        ov = rs[0][1]
        count_speakers.last = k1.count_speakers.last = {"cua_so": len(rs[0][0]), "bo_vi_so_0": 0, "noi_chong": round(ov, 3)}
        return G.dem_ghep([E for E, _ in rs], ov, float(t), int(m))
    count_speakers.last = None
    k1.count_speakers = count_speakers
    return lambda: setattr(k1, "count_speakers", cu)


V._mot = _mot

def selftest() -> None:
    """Cổng số 0 và cổng cắt đỉnh của cua_so2 hoạt động; khung seg phủ đúng độ dài tệp."""
    from vaudit import k1
    rng = np.random.default_rng(0)
    y = (0.1 * rng.standard_normal(16000 * 12)).astype(np.float32)
    y[16000 * 3:16000 * 9:2] = 0.0                       # 50 % mẫu số 0 ở 3–9 s
    cls = V.seg_logits(y).argmax(-1).ravel()
    assert int(len(y) * V.SEG_N // V.SEG_W) <= len(cls)
    V.seg_logits = lambda _y, _c=cls: np.eye(7)[np.full(len(_c), 1)][None]   # giả: mọi khung «một người»
    _, _, nz = cua_so2(y, k1, 1.5, embs=())
    assert nz >= 6, nz
    y2 = y.copy()
    y2[::50] = 1.0                                       # 2 % mẫu chạm toàn thang → cổng cắt đỉnh bỏ hết cửa sổ
    Es, _, nz2 = cua_so2(y2, k1, 1.5, embs=("x",))
    assert len(Es[0]) == 0 and nz2 == 0, (len(Es[0]), nz2)
    print("selftest ok", nz)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        V.quet(sys.argv[1], sys.argv[2].split(","))
