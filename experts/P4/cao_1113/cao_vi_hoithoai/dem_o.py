# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: dem tep / nguoi theo O (B7 vi) tren manifest + danh sach nghe tay ngau nhien rai deu cac o.
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/dem_o.py <manifest.json> [--nghe 24] [--seed 0]  -> in bang markdown"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np


def o_cua(r):
    m = r["meta"]
    out = []
    for e in m["edits"]:
        out.append(e["thao_tac_hoi_thoai"])
        out.append(f"vi_tri_{e['vi_tri']}")
        if e["op"] != "xoa_loi":
            out.append(e["op"])
    if not m["edits"]:
        out.append("tep_that")
    if 0 < m["ti_le_noi_chong"] <= 0.10:
        out.append("co_noi_chong_le_10" + ("_sua" if m["edits"] else "_that"))
    if m["edits"] and m["edits"][0]["start"] > 300:
        out.append("sua_cach_dau_hon_5_phut")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--nghe", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    recs = json.load(open(a.manifest, encoding="utf-8"))
    c = defaultdict(lambda: [0, set()])
    for r in recs:
        for o in o_cua(r):
            c[o][0] += 1
            c[o][1].add(r["meta"]["person"])
    print("| o | tep | nguoi | DAT (>= 10 / >= 5) |\n|---|---|---|---|")
    for o in sorted(c):
        n, p = c[o][0], len(c[o][1])
        print(f"| {o} | {n} | {p} | {'DAT' if n >= 10 and p >= 5 else 'chua'} |")
    ch = [r["meta"]["ti_le_noi_chong"] for r in recs if r["kind"] == "nguyen_ban"]
    if ch:
        print(f"\nnoi chong (tep that, n={len(ch)}): trung vi {np.median(ch):.3f}, p90 {np.percentile(ch, 90):.3f}, max {max(ch):.3f}, "
              f"= 0: {sum(x == 0 for x in ch)}")
    rng = np.random.default_rng(a.seed)
    by = defaultdict(list)
    for r in recs:
        by[(r["meta"]["edits"][0]["thao_tac_hoi_thoai"] if r["meta"]["edits"] else "tep_that")].append(r)
    pick = []
    while len(pick) < a.nghe and any(by.values()):
        for k in sorted(by):
            if by[k] and len(pick) < a.nghe:
                pick.append(by[k].pop(int(rng.integers(len(by[k])))))
    print("\n| # | id | o | nguoi | wav | cho sua (s) |\n|---|---|---|---|---|---|")
    base = os.path.join(os.path.dirname(os.path.abspath(a.manifest)), "..", "..", "realistic_v4")
    for i, r in enumerate(pick):
        e = r["meta"]["edits"][0] if r["meta"]["edits"] else None
        w = os.path.relpath(os.path.normpath(os.path.join(base, r["wav"])), "/data/work/longvnm/local/VoiceAudit_longvnm")
        cho = f"{e['start']:.2f}-{e['end']:.2f}" + (f" (joint {e['joint']:.2f})" if "joint" in e else "") if e else "-"
        print(f"| {i + 1} | {r['id']} | {e['thao_tac_hoi_thoai'] if e else 'tep_that'} | {r['meta']['person']} | `{w}` | {cho} |")


if __name__ == "__main__":
    main()
