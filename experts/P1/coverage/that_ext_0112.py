# -*- coding: utf-8 -*-
"""Tệp thật dev (p1_tunhien_v1 fold 0–2) với K1 ở chế độ extended (mặc định sản phẩm) → cảnh báo oan hàng 18 (ngôn ngữ) trên tệp thật.
Không chạm fold 3–4. Chỉ đọc dữ liệu; ghi RES/q0112_that_ext_<uv>.jsonl (chạy tiếp được). NHAT_KY 2.96.
  python that_ext_0112.py chay [uv=k1moi]
  python that_ext_0112.py bang [uv=k1moi]
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cham_chung as CC  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

CANH_BAO = ("ngôn ngữ khác", "nói chồng", "nhiều người nói", "kiểu nói ngoài phạm vi")


def _out(uv: str) -> str:
    return os.path.join(CC.RES, f"q0112_that_ext_{uv}.jsonl")


def chay(uv: str = "k1moi") -> None:
    import uv_3011 as V
    sys.path.insert(0, os.path.join(CC.ROOT, "experts", "P1", "build_cond"))
    from cham_dieu_kien import fold
    k1 = V._chuan_bi()
    go = V.ap(uv, k1) if uv != "k1moi" else (lambda: None)
    d = os.path.join(CC.V6, CC.BO_THAT)
    xong = set(V._doc_jl(_out(uv)))
    cs = [c for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8")) if fold(c["base"]) <= 2 and c["file"] not in xong]
    try:
        with open(_out(uv), "a", encoding="utf-8") as fh:
            for i, c in enumerate(cs):
                r = k1.check(os.path.join(d, c["file"]), extended=True, events=None)
                fh.write(json.dumps({"file": c["file"], "mong_doi": c["mong_doi"], "decision": r["decision"], "reasons": r["reasons"],
                                     "warnings": r["warnings"]}, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                if i % 50 == 0:
                    print(uv, i, len(cs), c["file"], r["decision"], flush=True)
    finally:
        go()
    print("xong that_ext", uv, flush=True)


def bang(uv: str = "k1moi") -> str:
    rs = [json.loads(x) for x in open(_out(uv), encoding="utf-8") if x.strip()]
    acc = [r for r in rs if r["mong_doi"] == "accept"]
    vao = [r for r in acc if r["decision"] != "04"]
    L = [f"# Tệp thật dev, K1 extended · {uv} (NHAT_KY 2.96)", "",
         f"- {len(rs)} tệp; accept {len(acc)}; accept không bị 04: {len(vao)}; chặn 04: {len(acc) - len(vao)}", "",
         "| cảnh báo | k/n (tệp accept không bị 04) | Wilson 95 % | vi | en |", "|---|---|---|---|---|"]
    for w in CANH_BAO:
        k = sum(w in r["warnings"] for r in vao)
        lo, hi = wilson(k, len(vao))
        by = collections.Counter(r["file"].split("/")[0] for r in vao if w in r["warnings"])
        L.append(f"| {w} | {k}/{len(vao)} | {100 * lo:.1f}–{100 * hi:.1f} % | {by.get('vi', 0)} | {by.get('en', 0)} |")
    s = "\n".join(L)
    open(os.path.join(CC.RES, f"THAT_EXT_{uv}_0112.md"), "w", encoding="utf-8").write(s + "\n")
    return s


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    f = {"chay": chay, "bang": lambda *a: print(bang(*a))}[sys.argv[1]]
    f(*sys.argv[2:])
