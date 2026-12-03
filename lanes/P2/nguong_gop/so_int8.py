# -*- coding: utf-8 -*-
"""P0 cau 6: so THEO CAP nhan e2e int8 CPU (luot chinh thuc 19/10, e2e_v9F_scrape_len.json, P0 da bo tap khoa) voi luot GPU fp32 cua P2
(_p2_scrape_all_gpu) tren cung id. Ra lanes/P2/nguong_gop/SO_INT8_FP32.md. CLI: python lanes/P2/nguong_gop/so_int8.py"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, ".tmp_v6", "results")
ED = ("02", "03")


def doc(tag: str) -> dict:
    with open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
        return {r["id"]: r for r in json.load(fh)["rows"]}


def main() -> int:
    from v6.product import e2e_test as ET
    a, b = doc("_scrape_len"), doc("_p2_scrape_all_gpu")
    chung = sorted(set(a) & set(b))
    L = ["# P2 · So theo cặp nhãn e2e int8 (CPU, lượt chính thức 19/10) và fp32 (GPU, lượt P2) trên bộ cào\n",
         f"Cùng id: {len(chung)} (int8 {len(a)} dòng sau khi P0 bỏ tập khoá; fp32 {len(b)}). Hai lượt cùng `thresholds_v9F.json` + lencal, cùng định tuyến fold.\n",
         "| Bộ | Loại | n | đổi nhãn | Req 4 int8 | Req 4 fp32 | Req 2 int8 | Req 2 fp32 |", "|---|---|---|---|---|---|---|---|"]
    for s in ("scrapevi", "scrapeen"):
        ids = [i for i in chung if a[i]["set"] == s]
        ra, rb = [a[i] for i in ids], [b[i] for i in ids]
        ma, mb = ET.contract_metrics(ra, boot=False), ET.contract_metrics(rb, boot=False)
        doi = Counter((a[i]["got"], b[i]["got"]) for i in ids if a[i]["got"] != b[i]["got"])
        f = lambda kn: f"{kn[0]}/{kn[1]} = {100 * kn[0] / kn[1]:.1f} %" if kn[1] else "—"     # noqa: E731
        L.append(f"| {s} | tất cả | {len(ids)} | {sum(doi.values())} ({100 * sum(doi.values()) / len(ids):.1f} %) | {f(ma['req4'])} | {f(mb['req4'])} | "
                 f"{f(ma['req2'])} | {f(mb['req2'])} |")
        L.append(f"\n{s}: cặp (int8 → fp32) đổi nhãn: {dict(doi.most_common())}\n" if doi else "")
        that = [i for i in ids if a[i]["exp"] == "01"]
        d4 = Counter((a[i]["got"] in ED, b[i]["got"] in ED) for i in that)
        L.append(f"{s}, tệp thật: vu oan chỉ ở int8 {d4[(True, False)]}, chỉ ở fp32 {d4[(False, True)]}, cả hai {d4[(True, True)]}.\n")
    out = os.path.join(HERE, "SO_INT8_FP32.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(x for x in L if x is not None) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
