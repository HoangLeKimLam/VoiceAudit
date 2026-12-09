# -*- coding: utf-8 -*-
"""Danh gia truc tiep `p3_v4/score.py` tren 120 tep dai 1-10 phut (`p3dai`, 60 tep >= 5 phut, sua o dau / giua / cuoi > 300 s)
VA do toc do CPU RTF (warm) tren tep 300 s (ngan sach <= 0,06).

CLI: python experts/P3/p3_v4/src/eval_long_v4.py [--max-per-kind 6] [--out experts/P3/p3_v4/reports/dai_p3v4.md]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
V4_DIR = os.path.dirname(HERE)
P3_DIR = os.path.dirname(V4_DIR)
BASE = os.path.dirname(os.path.dirname(P3_DIR))
for p in (BASE, V4_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402


def segment_hits(scores: np.ndarray, thr: float, edits: list[dict], dt: float = 0.02) -> tuple[int, int, int, int]:
    """Dem (so doan trung, tong so doan, so doan >300s trung, tong so doan >300s) tren duong diem khung."""
    hit_all = tot_all = hit_gt300 = tot_gt300 = 0
    T = len(scores)
    for e in edits:
        if e.get("kind") != "segment":
            continue
        a, b = float(e["start"]), float(e["end"])
        i0, i1 = max(0, int(a / dt)), min(T, int(b / dt) + 1)
        ok = bool(i1 > i0 and float(np.max(scores[i0:i1])) >= thr)
        tot_all += 1
        hit_all += int(ok)
        if a >= 300.0:
            tot_gt300 += 1
            hit_gt300 += int(ok)
    return hit_all, tot_all, hit_gt300, tot_gt300


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-per-kind", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(V4_DIR, "reports", "dai_p3v4.md"))
    a = ap.parse_args()

    import importlib.util
    sp = importlib.util.spec_from_file_location("p3v4_score_long", os.path.join(V4_DIR, "score.py"))
    S4 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S4)
    V4_DATA = os.path.join(BASE, "data_labels", "realistic_v4")
    mp = os.path.join(BASE, "data_labels", "v6", "p3dai", "manifest.json")
    rows = [r for r in json.load(open(mp, encoding="utf-8")) if r["meta"].get("nhom_do_dai") == "1-10ph"]
    thr_doc = json.load(open(os.path.join(V4_DIR, "thr_p3v4.json"), encoding="utf-8"))

    by_grp = defaultdict(list)
    for r in rows:
        by_grp[(r["meta"]["lang"], r["kind"])].append(r)

    stats = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # [n, file_hit, seg_hit, seg_tot, gt300_hit, gt300_tot]
    t0 = time.time()
    for (lg, kind), lst in sorted(by_grp.items()):
        th = thr_doc["B_can_bang"][lg]
        for r in lst[:a.max_per_kind]:
            wp = os.path.normpath(os.path.join(V4_DATA, r["wav"]))
            out = S4.score(wp, {"lang": lg})
            eds = r["meta"].get("edits") or []
            fhit = (
                float(np.max(out["den"])) >= th["den"]
                or float(np.max(out["voi"])) >= th["voi"]
                or float(out["nen"]) >= th["nen"]
                or float(out["giong"]) >= th["giong"]
            )
            sh = st_ = gh = gt = 0
            if kind == "nen_cuc_bo":
                sh, st_, gh, gt = segment_hits(out["den"], th["den"], eds)
                fhit = float(np.max(out["den"])) >= th["den"]
            elif kind == "giong_cuc_bo":
                sh, st_, gh, gt = segment_hits(out["voi"], th["voi"], eds)
                fhit = float(np.max(out["voi"])) >= th["voi"]
            elif kind == "nen_toan_cuc":
                fhit = float(out["nen"]) >= th["nen"]
            elif kind == "giong_toan_cuc":
                fhit = float(out["giong"]) >= th["giong"]
            st = stats[(lg, kind)]
            st[0] += 1
            st[1] += int(fhit)
            st[2] += sh
            st[3] += st_
            st[4] += gh
            st[5] += gt

    # Benchmark warm CPU RTF on 300s audio (P3-only given ctx, AND standalone)
    rtf_lines = S4.benchmark_300s()
    L = [
        "# Kiểm định tệp dài 1–10 phút (`p3dai`) & tốc độ CPU RTF (`p3_v4`)",
        "",
        "Dùng ngưỡng điểm vận hành `B_can_bang` (đúng ngân sách `0,005 / 0,0025`).",
        "",
        "| ngôn ngữ | kiểu | n tệp | bắt đúng tệp (hoặc FA nếu 01) | đoạn trúng / tổng | đoạn > 5 phút trúng / tổng |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (lg, kind), v in sorted(stats.items()):
        seg_s = f"{v[2]}/{v[3]} ({v[2]/max(v[3],1):.2f})" if v[3] else "-"
        g3_s = f"{v[4]}/{v[5]} ({v[4]/max(v[5],1):.2f})" if v[5] else "-"
        L.append(f"| {lg} | {kind} | {v[0]} | {v[1]}/{v[0]} ({v[1]/max(v[0],1):.2f}) | {seg_s} | {g3_s} |")
    L += ["", "## Tốc độ 300 s (warm)", ""] + rtf_lines
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {a.out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
