# -*- coding: utf-8 -*-
"""Hàng 24 «Tốc độ phát ±5 %» (NHAT_KY 2.62): đo hệ quả của K1 trên bộ CÓ SẴN p1_tocdo_v1 (Antigravity dựng 30/11, Huấn duyệt).
So mỗi biến thể với bản gốc cùng `base` (ca tocdo.goc_0pct). Luật chốt trước (2.62):
  trong phạm vi |pct| ≤ 5 (m05, m03, p03, p05; cả giu_cao_do và doi_cao_do): ĐẠT khi số tệp đổi quyết định ≤ 2 % (Wilson) VÀ 0 tệp thêm 04.
  Báo hai cách đếm: đổi quyết định / đổi bất kỳ cảnh báo (bỏ cảnh báo cố định 0,3 s). Ngoài phạm vi (8 / 12 / 15 %) chỉ báo.
  python do_tocdo24_3011.py [uv=k1moi]   → .tmp_v6/results/q3011_tocdo24_<uv>.jsonl + TOCDO24_<uv>_3011.md
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chay_ghep19_3011  # noqa: E402,F401  (vá JSON numpy, SPKsw, SPKgh)
import uv_3011 as V  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

BO = "p1_tocdo_v1"


def _w(k: int, n: int) -> str:
    lo, hi = wilson(k, n) if n else (0.0, 0.0)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * lo:.1f}–{100 * hi:.1f})"


def chay(uv: str) -> str:
    k1 = V._chuan_bi()
    d = os.path.join(V.V6, BO)
    cases = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    out = os.path.join(V.RES, f"q3011_tocdo24_{uv}.jsonl")
    xong = V._doc_jl(out)
    go = V.U.ap(uv, k1, V.DEV)
    try:
        with open(out, "a", encoding="utf-8") as fo:
            for i, c in enumerate(cases):
                if c["file"] in xong:
                    continue
                r = k1.check(os.path.join(d, c["file"]))
                fo.write(json.dumps({"file": c["file"], "decision": r["decision"], "reasons": r["reasons"],
                                     "warnings": r["warnings"]}, ensure_ascii=False) + "\n")
                fo.flush()
                if i % 25 == 0:
                    print(i, len(cases), c["file"], r["decision"], flush=True)
    finally:
        go()
    return out


def tom(uv: str) -> str:
    cases = {c["file"]: c for c in json.load(open(os.path.join(V.V6, BO, "cases.json"), encoding="utf-8"))}
    R = V._doc_jl(os.path.join(V.RES, f"q3011_tocdo24_{uv}.jsonl"))
    assert set(R) == set(cases), f"thiếu {len(set(cases) - set(R))} tệp"
    goc = {c["base"]: R[f] for f, c in cases.items() if c["ca"] == "tocdo.goc_0pct"}
    canh = lambda r: sorted(w for w in r["warnings"] if "0,3 s" not in w)  # noqa: E731
    nhom = collections.defaultdict(lambda: [0, 0, 0, 0])               # n, đổi quyết định, đổi cảnh báo, thêm 04
    trong = [0, 0, 0, 0]
    for f, c in cases.items():
        if c["ca"] == "tocdo.goc_0pct":
            continue
        g, r = goc[c["base"]], R[f]
        x = (1, r["decision"] != g["decision"], canh(r) != canh(g), r["decision"] == "04" and g["decision"] != "04")
        k = (c["che_do"], c["pct"])
        nhom[k] = [a + int(b) for a, b in zip(nhom[k], x)]
        if abs(c["pct"]) <= 5:
            trong = [a + int(b) for a, b in zip(trong, x)]
    L = [f"# Hàng 24 · hệ quả tốc độ phát trên `{BO}` · {uv} (NHAT_KY 2.62)", "",
         f"- Bản gốc: {collections.Counter(g['decision'] for g in goc.values())}", "",
         "| chế độ | pct | n | đổi quyết định | đổi cảnh báo | thêm 04 |", "|---|---|---|---|---|---|"]
    for (cd, p), (n, a, b, z) in sorted(nhom.items()):
        L.append(f"| {cd} | {p:+d} | {n} | {a} | {b} | {z} |")
    n, a, b, z = trong
    ok = n and a / n <= 0.02 and z == 0
    L += ["", f"**Trong ±5 %:** đổi quyết định {_w(a, n)} · đổi cảnh báo {_w(b, n)} · thêm 04: {z} → **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**"]
    p = os.path.join(V.RES, f"TOCDO24_{uv}_3011.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    uv = sys.argv[1] if len(sys.argv) > 1 else "k1moi"
    chay(uv)
    print(tom(uv))
