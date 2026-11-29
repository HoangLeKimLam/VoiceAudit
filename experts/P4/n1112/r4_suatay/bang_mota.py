# -*- coding: utf-8 -*-
"""Bang thong ke MO TA tu mo_ta.pkl (trung vi [p25, p75] / ti le) theo bo x ngon ngu x thao tac. Chi mo ta, khong chon.
  python experts/P4/n1112/r4_suatay/bang_mota.py <mo_ta.pkl> [<mo_ta_r4.pkl>]"""
import pickle
import sys

import numpy as np


def q(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return "—" if not len(v) else f"{np.median(v):.2f} [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}]"


def pct(v):
    v = list(v)
    return "—" if not v else f"{100 * np.mean(v):.0f} %"


rows = [r for p in sys.argv[1:] for r in pickle.load(open(p, "rb"))]
for r in rows:
    if r["bo"] in ("natvi", "naten"):
        r["bo"] = f"dev_{r['muc']}"
bos = list(dict.fromkeys(r["bo"] for r in rows))
print("| bộ | lang | thao tác | n | dài đoạn dán s | số từ | fade 0 / ≤10 / >10 ms | cùng tệp | dB tại mối (so p95) | ≤ −30 dB | hố fade dB | lệch âm lượng dB | nhảy phổ (×TV tệp) | sàn nhiễu dB | dài tệp s |")
print("|" + "---|" * 15)
for lg in ("vi", "en"):
    for op in ("thay", "chen", "xoa"):
        for b in bos:
            R = [r for r in rows if r["bo"] == b and r["lang"] == lg and r["op"] == op]
            if not R:
                continue
            fd = [r["fade"] for r in R if r["fade"] is not None]
            f = "/".join(f"{100 * np.mean(c):.0f}" for c in ([x == 0 for x in fd], [0 < x <= 10 for x in fd], [x > 10 for x in fd])) if fd else "—"
            print(f"| {b} | {lg} | {op} | {len(R)} | {q(r['dlen'] for r in R)} | {q(r['nw'] for r in R)} | {f} | "
                  f"{pct(r['donor'] == 'cung_ban_ghi' for r in R if r['donor']) } | {q(r['db_cut'] for r in R)} | {pct(r['db_cut'] <= -30 for r in R)} | "
                  f"{q(r['dip'] for r in R)} | {q(r['step'] for r in R)} | {q(r['sjump'] for r in R)} | {q(r['floor'] for r in R)} | {q(r['dur'] for r in R)} |")
