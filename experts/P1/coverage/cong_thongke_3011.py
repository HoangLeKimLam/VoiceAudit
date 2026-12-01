# -*- coding: utf-8 -*-
"""Hai cổng «đạt» cho mọi hàng trên T1.x P1 (NHAT_KY 2.65). Chỉ đọc RES/k1_axes_q3011p1set_<uv>.json.
  Cổng 100 % (2.27): mọi tệp của mọi ca của hàng đúng, cả vi lẫn en.
  Cổng T (2.65, đặt SAU khi xem số): mỗi ca (gộp vi + en) đúng ≥ 90 % VÀ gộp cả hàng Wilson 95 % cận dưới ≥ 80 %.
  Với ứng viên (không phải mốc): thêm điều kiện không hàng nào khác tụt so với mốc (số tệp đúng theo hàng).
  python cong_thongke_3011.py <mốc> [ứng viên ...]      ví dụ: k1moi M12b_r85_30_20
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import theo_hang as TH  # noqa: E402
from cham_chung import RES  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402


def doc(uv: str) -> list:
    return json.load(open(os.path.join(RES, f"k1_axes_q3011p1set_{uv}.json"), encoding="utf-8"))


def hang(ca: str) -> str:
    try:
        return TH.hang_cua(ca)
    except KeyError:
        return "khác: " + ca.split(".")[0]


def theo_hang(rows: list) -> dict:
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        out[hang(r["ca"])][r["ca"]].append(r)
    return out


def cong(cas: dict) -> dict:
    k = sum(r["ok"] for fs in cas.values() for r in fs)
    n = sum(len(fs) for fs in cas.values())
    lo = wilson(k, n)[0] if n else 0.0
    ty = {ca: sum(r["ok"] for r in fs) / len(fs) for ca, fs in cas.items()}
    ca_min = min(ty, key=ty.get)
    c100 = all(r["ok"] for fs in cas.values() for r in fs)
    cT = all(v >= 0.90 for v in ty.values()) and lo >= 0.80
    return {"k": k, "n": n, "lo": lo, "ca_min": ca_min, "ty_min": ty[ca_min], "c100": c100, "cT": cT}


def bang(moc: str, uvs: list) -> str:
    M = theo_hang(doc(moc))
    L = [f"# Hai cổng trên T1.x P1 · mốc {moc} (NHAT_KY 2.65; cổng T đặt SAU khi xem số)", "",
         "| hàng | đúng k/n | Wilson cận dưới | ca thấp nhất | cổng 100 % | cổng T |", "|---|---|---|---|---|---|"]
    gm = {}
    for h in sorted(M):
        g = gm[h] = cong(M[h])
        L.append(f"| {h} | {g['k']}/{g['n']} | {100 * g['lo']:.1f} % | {g['ca_min']} {100 * g['ty_min']:.0f} % | "
                 f"{'ĐẠT' if g['c100'] else '–'} | {'ĐẠT' if g['cT'] else '–'} |")
    for uv in uvs:
        U = theo_hang(doc(uv))
        tut = [h for h in M if sum(r["ok"] for fs in U[h].values() for r in fs) < gm[h]["k"]]
        L += ["", f"## Ứng viên {uv} (so mốc {moc}) · hàng tụt: {', '.join(tut) or '—'}", "",
              "| hàng | đúng k/n (mốc) | Wilson cận dưới | ca thấp nhất | cổng 100 % | cổng T (kèm không tụt) |", "|---|---|---|---|---|---|"]
        for h in sorted(U):
            g = cong(U[h])
            if g["k"] == gm[h]["k"] and g["cT"] == gm[h]["cT"]:
                continue
            L.append(f"| {h} | {g['k']}/{g['n']} ({gm[h]['k']}) | {100 * g['lo']:.1f} % | {g['ca_min']} {100 * g['ty_min']:.0f} % | "
                     f"{'ĐẠT' if g['c100'] and not tut else '–'} | {'ĐẠT' if g['cT'] and not tut else '–'} |")
    p = os.path.join(RES, f"CONG_THONGKE_{moc}_3011.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(bang(sys.argv[1], sys.argv[2:]))
