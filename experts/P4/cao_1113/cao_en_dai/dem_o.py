# -*- coding: utf-8 -*-
"""cao_en_dai: dem tep / nguoi theo O (PHU_DU_LIEU_P4_1211 §6 A2-en, A3, A4-en) tu manifest -> bang markdown (in ra stdout).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.dem_o data_labels/v6/p4_cao_en_dai/manifest.json"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def dem(recs: list[dict]) -> list[tuple[str, int, int]]:
    """[(o, so tep, so nguoi)] (ham thuan). O tinh theo do dai TEP RA (meta.dur_s)."""
    o = defaultdict(lambda: [0, set()])

    def add(k: str, r: dict) -> None:
        o[k][0] += 1
        o[k][1].add(r["meta"]["person"])
    for r in recs:
        m, d = r["meta"], r["meta"]["dur_s"]
        nh = "1-10 phut" if 60 <= d <= 600 else "ngoai 1-10 phut"
        add(f"{r['kind']} · {nh}", r)
        if d >= 300:
            add(f"{r['kind']} · >= 5 phut", r)
        for e in m["edits"]:
            add(f"{r['kind']} · vi tri {e['vi_tri']}", r)
            if d >= 300 and e["cach_dau_s"] > 300:
                add(f"{r['kind']} · tep >= 5 phut, cho sua cach dau > 5 phut", r)
            add(f"{r['kind']} · che giau {m.get('muc_che_giau') or 'vua'}", r)
    return sorted((k, v[0], len(v[1])) for k, v in o.items())


def main() -> None:
    recs = json.load(open(sys.argv[1], encoding="utf-8"))
    print("| ô | tệp | người | ĐẠT (≥ 10 tệp, ≥ 5 người) |\n|---|---|---|---|")
    for k, n, p in dem(recs):
        print(f"| {k} | {n} | {p} | {'ĐẠT' if n >= 10 and p >= 5 else 'thiếu'} |")
    print(f"\nTổng: {len(recs)} bản ghi, {len({r['meta']['person'] for r in recs})} người, "
          f"{sum(r['meta']['dur_s'] for r in recs) / 3600:.2f} h âm thanh (kể cả bản sửa).")


if __name__ == "__main__":
    t = [{"kind": "xoa_loi", "meta": {"person": "p1", "dur_s": 400, "edits": [{"vi_tri": "cuoi", "cach_dau_s": 350}]}},
         {"kind": "nguyen_ban", "meta": {"person": "p2", "dur_s": 120, "edits": []}}]
    assert ("xoa_loi · tep >= 5 phut, cho sua cach dau > 5 phut", 1, 1) in dem(t) and ("nguyen_ban · 1-10 phut", 1, 1) in dem(t)
    main()
