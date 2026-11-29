"""Chặn oan tệp thật v1 dev theo HAI cách đếm cho một ứng viên chấm chung (luật xác nhận NHAT_KY 2.31, không đổi ngưỡng).
Cách nhóm: mọi 04 trên tệp đáp án «nhận» là chặn oan. Cách P1: 04 mà phép đo độc lập (Brouhaha, doc_lap_2611.jsonl) xác nhận → chặn đúng.
«cắt đỉnh», «quá 4 người», «không phải ghi âm lời nói»: chưa có phép đo độc lập → tính chặn oan (báo riêng).

  .venv/Scripts/python.exe experts/P1/coverage/dem_p1.py goc C12+V4 ...
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, ".tmp_v6", "results")
DL = os.path.join(ROOT, "data_labels", "v6", "p1_tunhien_v1", "_kiem", "doc_lap_2611.jsonl")


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if not n:
        return "0/0"
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f} % ({100 * (c - h):.1f}–{100 * (c + h):.1f})"


def xac_nhan(ly: str, d: dict | None) -> bool | None:
    """True: phép đo độc lập xác nhận vi phạm · False: không xác nhận · None: lý do không có phép đo độc lập."""
    if d is None:
        return False
    if "quá ít tiếng nói" in ly:
        return d["loi_bh_s"] < 2 or d["loi_bh_pct"] < 30
    if "quá nhỏ" in ly:
        return d["muc_loi_dbfs"] < -40
    if "băng hẹp" in ly:
        return d["e_6_8k_db"] < -50
    return None


def dem(uv: str) -> str:
    dl = {r["file"]: r for r in map(json.loads, open(DL, encoding="utf-8"))}
    rows = [json.loads(x) for x in open(os.path.join(RES, f"p1chung_that_{uv}.jsonl"), encoding="utf-8")]
    acc = [r for r in rows if r["mong_doi"] == "accept"]
    L = []
    for lg in ("vi", "en", "gộp"):
        a = [r for r in acc if lg == "gộp" or r["file"].startswith(lg + "/")]
        b = [r for r in a if r["decision"] == "04"]
        # tệp bị chặn đúng theo P1 khi MỌI lý do 04 đều được xác nhận (một lý do không xác nhận → vẫn tính oan)
        dung = [r for r in b if all(xac_nhan(ly, dl.get(r["file"])) is True for ly in r["reasons"])]
        L.append(f"| {uv} | {lg} | {wilson(len(b), len(a))} | {wilson(len(b) - len(dung), len(a))} |")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("| ứng viên | ngôn ngữ | chặn oan cách nhóm | chặn oan cách P1 |\n|---|---|---|---|")
    for u in sys.argv[1:]:
        print(dem(u))
