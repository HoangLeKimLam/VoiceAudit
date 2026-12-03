# -*- coding: utf-8 -*-
"""P2 — AUC cong 01 theo MUC CHE GIAU (P0 cau 9: bao them vung / thuong / ky). Tep sua cua tung muc so voi MOI tep that tu nhien
cung ngon ngu (OOF). Doc diem OOF tu quet.nap_oof(). Ra: lanes/P2/cong01/CHE_GIAU_CONG01.md
Chay: .venv/Scripts/python.exe lanes/P2/cong01/che_giau.py"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hoc_cong as HC  # noqa: E402
import numpy as np  # noqa: E402
import quet as Q  # noqa: E402

MUC = ("vung", "hon_hop", "ky", "khong_ghi")
TEN_MUC = {"vung": "vụng", "hon_hop": "hỗn hợp (thường)", "ky": "kỹ", "khong_ghi": "không ghi mức"}
OUT_MD = os.path.join(HERE, "CHE_GIAU_CONG01.md")


def muc_cua(meta: dict) -> str:
    return str(meta.get("muc_che_giau") or "khong_ghi")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    Z = Q.nap_oof()
    tn = Z["tn"]
    meta = {}
    for bo in ("natvi", "naten"):
        with open(os.path.join(HC.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
            meta.update({e["id"]: e["meta"] for e in json.load(fh)})
    thieu = [i for i in tn.ids if i not in meta]
    if thieu:
        raise SystemExit(f"{len(thieu)} id khong co trong manifest, vd {thieu[:3]}")
    muc = np.array([muc_cua(meta[i]) for i in tn.ids])
    L = ["# AUC cổng 01 theo mức che giấu — THỬ NGHIỆM (OOF tập tự nhiên, GPU fp32)", "",
         "Sinh bởi `lanes/P2/cong01/che_giau.py`. Mỗi ô: AUC của tệp sửa ở mức đó so với mọi tệp thật cùng ngôn ngữ · (số tệp sửa).", "",
         "| Biến thể | ngôn ngữ | " + " | ".join(TEN_MUC[m] for m in MUC) + " | tất cả |", "|---|---|" + "---|" * (len(MUC) + 1)]
    for ten, (s_tn, _) in Z["S"].items():
        for lg in ("vi", "en"):
            that = (tn.y == 0) & (tn.lang == lg)
            o = []
            for m in MUC + ("*",):
                sua = (tn.y == 1) & (tn.lang == lg) & ((muc == m) if m != "*" else True)
                k = np.where(that | sua)[0]
                o.append(f"{HC.auc(tn.y[k], s_tn[k]):.3f} ({int(sua.sum())})" if sua.sum() else "—")
            L.append(f"| {ten} | {lg} | " + " | ".join(o) + " |")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
