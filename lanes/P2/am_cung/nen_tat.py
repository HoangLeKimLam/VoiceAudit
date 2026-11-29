# -*- coding: utf-8 -*-
"""P2 — DONG BAO NHAM CO ROI VAO CHO «NEN TAT HAN» KHONG: voi moi dong doan cua bo am cung (data_labels/v6/p2xamcung), do tren chinh tep do
ti le khung 10 ms «tat» (nang luong sat san cua tep, hoac < -75 dBFS) trong ± 0,5 s quanh diem bao, roi xep phan vi so voi moi vi tri khac
cua tep. Ngau nhien: phan vi trung vi ~50, khoang 25 % so dong >= 75.

  python lanes/P2/am_cung/nen_tat.py        ·        python lanes/P2/am_cung/nen_tat.py selftest"""
from __future__ import annotations

import json
import os
import sys
from math import comb

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

HOP = 160                 # 10 ms o 16 kHz
NUA_CUA_SO = 50           # ± 0,5 s
SAN_TAT_DB = -75.0        # san duoi muc nay = im lang so (cong on / khu on cua ung dung tat han nen)
CACH_SAN_DB = 6.0


def nang_luong_db(y: np.ndarray) -> np.ndarray:
    n = len(y) // HOP
    return 10 * np.log10((y[:n * HOP].reshape(n, HOP) ** 2).mean(1) + 1e-12)


def ti_le_tat(e: np.ndarray) -> tuple[np.ndarray, float]:
    """(ti le khung tat trong ± 0,5 s quanh moi khung, san p1 cua tep)."""
    floor = float(np.percentile(e, 1))
    off = (e < max(floor + CACH_SAN_DB, SAN_TAT_DB)).astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(off)])
    i = np.arange(len(e))
    a, b = np.maximum(0, i - NUA_CUA_SO), np.minimum(len(e), i + NUA_CUA_SO)
    return (cs[b] - cs[a]) / np.maximum(1, b - a), floor


def p_nhi_thuc(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    return float(sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def selftest() -> None:
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(16000 * 6) * 0.1).astype(np.float32)
    y[16000 * 2:16000 * 3] = 0.0
    e = nang_luong_db(y)
    frac, floor = ti_le_tat(e)
    assert len(e) == 600 and floor < -100 and frac[250] > 0.9 and frac[500] == 0.0
    assert abs(p_nhi_thuc(0, 5, 0.3) - 1.0) < 1e-12 and abs(p_nhi_thuc(5, 5, 0.5) - 1 / 32) < 1e-12
    print("selftest dat")


def main() -> int:
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    import soundfile as sf

    from v6 import common as C
    sys.stdout.reconfigure(encoding="utf-8")
    man = json.load(open(os.path.join(BASE, "data_labels", "v6", "p2xamcung", "manifest.json"), encoding="utf-8"))
    res: dict[str, list] = {}
    for r in man:
        y, _ = sf.read(C.abs_wav(r["wav"]), dtype="float32")
        frac, floor = ti_le_tat(nang_luong_db(y))
        for d in r["meta"]["am_cung"]["dong"]:
            if d["pham_vi"] != "doan":
                continue
            i = min(len(frac) - 1, int((d["start"] + d["end"]) / 2 * 100))
            res.setdefault(d["chuyen_gia"], []).append({"pv": float((frac < frac[i]).mean() * 100), "san_tat": floor < SAN_TAT_DB})
    print("chuyen gia | so dong doan | tep co san tat (< -75 dBFS) | phan vi «khung tat quanh diem bao»: trung vi · so dong >= 75 (p nhi thuc so voi 25 %) · so dong <= 25")
    for cg, v in sorted(res.items(), key=lambda t: -len(t[1])):
        pv = [x["pv"] for x in v]
        hi, lo = sum(p >= 75 for p in pv), sum(p <= 25 for p in pv)
        print(f"  {cg:5s} | {len(v):3d} | {sum(x['san_tat'] for x in v):3d} | trung vi {np.median(pv):3.0f} · >= 75: {hi} (p = {p_nhi_thuc(hi, len(v), 0.25):.4f}) · <= 25: {lo} (p = {p_nhi_thuc(lo, len(v), 0.25):.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
