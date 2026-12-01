# -*- coding: utf-8 -*-
"""Hàng 12 (NHAT_KY 2.69): đếm lại ca tinhieu.matTH_* theo CÁCH ĐẾM P1, chỉ đọc RES/k1_axes_q3011p1set_<uv>.json.
Cách đếm gốc (v6/coverage/k1_axes.judge): mốc khớp khi |a − t0| ≤ tol và |b − t1| ≤ tol.
Cách đếm P1: |a − t0| ≤ tol + f + 1e-9 và |b − t1| ≤ tol + f + 1e-9, f = một khung codec ở 16 kHz (opus 20 ms, mp3 MPEG-2 L3 36 ms,
aac 64 ms, wav 0). Đặt SAU khi thấy 12 mốc trễ (2.67) → luôn báo cả hai cách. Tệp sai vì lý do khác mốc giữ nguyên là sai.
  python dem_lai12_3011.py <uv> [uv ...]        → RES/DEM_LAI12_3011.md
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cham_chung import RES  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

KHUNG = {".opus": 0.020, ".mp3": 0.036, ".m4a": 0.064, ".aac": 0.064, ".wav": 0.0}
CHI_MOC = re.compile(r"^moc mat tin hieu ")


def khung(f: str) -> float:
    return KHUNG[os.path.splitext(f)[1].lower()]


def moc(r: dict) -> list:
    det = " ".join(r.get("warn_detail", {}).get("có đoạn mất tín hiệu", []))
    return [(float(a), float(b)) for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)", det)]


def dung_p1(r: dict) -> bool:
    if r["ok"]:
        return True
    if not r["loi"] or not all(CHI_MOC.match(x) for x in r["loi"]):
        return False
    t0, t1, tol = r["exp"]["drop"]
    s = tol + khung(r["file"]) + 1e-9
    return any(abs(a - t0) <= s and abs(b - t1) <= s for a, b in moc(r))


def bang(uvs: list) -> str:
    L = ["# Hàng 12 · đếm lại theo cách P1 (NHAT_KY 2.69; luật đặt SAU khi thấy mốc trễ → báo cả hai cách)", ""]
    for uv in uvs:
        R = [r for r in json.load(open(os.path.join(RES, f"k1_axes_q3011p1set_{uv}.json"), encoding="utf-8"))
             if r["ca"].startswith("tinhieu.matTH")]
        g, p = collections.Counter(), collections.Counter()
        n = collections.Counter(r["ca"] for r in R)
        for r in R:
            g[r["ca"]] += r["ok"]
            p[r["ca"]] += dung_p1(r)
        kg, kp, N = sum(g.values()), sum(p.values()), len(R)
        L += [f"## {uv}: gốc {kg}/{N} (Wilson cận dưới {100 * wilson(kg, N)[0]:.1f} %) · P1 {kp}/{N} "
              f"(Wilson cận dưới {100 * wilson(kp, N)[0]:.1f} %)", "",
              "| ca | gốc | P1 | cổng T ca ≥ 90 % (P1) |", "|---|---|---|---|"]
        L += [f"| {c} | {g[c]}/{n[c]} | {p[c]}/{n[c]} | {'đạt' if p[c] / n[c] >= 0.9 else '–'} |" for c in sorted(n)]
        L.append("")
    out = os.path.join(RES, "DEM_LAI12_3011.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


def selftest() -> None:
    r = {"ok": False, "file": "x.opus", "loi": ["moc mat tin hieu [(4.04, 4.29)] (mong doi 4.00–4.30 ± 0.04)"],
         "exp": {"drop": [4.0, 4.3, 0.04]}, "warn_detail": {"có đoạn mất tín hiệu": ["4.04–4.29 s"]}}
    assert dung_p1(r)
    r2 = dict(r, warn_detail={"có đoạn mất tín hiệu": ["4.16–4.29 s"]})
    assert not dung_p1(r2)
    assert not dung_p1(dict(r, loi=["thieu canh bao ['có đoạn mất tín hiệu']"]))
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        print(bang(sys.argv[1:]))
