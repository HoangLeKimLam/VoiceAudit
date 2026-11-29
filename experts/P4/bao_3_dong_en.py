# -*- coding: utf-8 -*-
"""P4 (09/11) - so tieng Anh theo quyet dinh «EDACC / VoxPopuli = tep that da qua xu ly» (lanes/DE_XUAT/0911_P4_en-nguon-da-xu-ly.md), cung thuoc bao_3_dong:
  (a)  toan bo (nhu cu);
  (b1) GIU NGUONG (a), vu oan tach: tep that tho (AMI ...) / tep that da xu ly (EDACC, VoxPopuli); 7a / 7b tren moi tep;
  (b2) CHAT nhu VSS: nguong dat tren tep that khong EDACC / VoxPopuli, do tren moi tep khong thuoc hai nguon do (that + sua);
  (c)  rieng EDACC / VoxPopuli o nguong (b2).
  python -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_t5 [--f03 0.005] [--out <md>]"""
from __future__ import annotations

import argparse
import gc
import os
import sys

BASE = os.environ.get("VA_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)

from v6.boundary import fuse9 as F9  # noqa: E402
from v6.boundary import fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

KEYS = ("1", "2", "3", "4", "7a", "7b")
XL = ("edacc", "voxp")
SET = "v6naten"


def dem(recs: list, chon) -> tuple:
    that = [r for r in recs if r["set"] == SET and r["expected"] == "01" and r["final"] != "04" and chon(r["id"])]
    loai = [{RC.row_type(x) for x in r["rows"]} for r in that]
    return (sum(bool(t & {"ghep", "xoa"}) for t in loai), len(that))


def chi_so(recs: list) -> dict:
    m = RC.metrics([r for r in recs if r["set"] == SET])
    return {k: float(m.get(k, float("nan"))) for k in KEYS}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound", required=True)
    ap.add_argument("--f03", type=float, default=0.005)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = lambda c: c.records(a.f03, 0.005, 0.0025, 0.0, fspl=0.0, snap=False, typed=False)  # noqa: E731
    pct = lambda t: f"{t[0]}/{t[1]} = {100 * t[0] / max(t[1], 1):.1f} %"  # noqa: E731
    ctx = F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS)
    recs = run(ctx)
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    tho, xl = (lambda i: src[i] not in XL), (lambda i: src[i] in XL)
    A = (pct(dem(recs, lambda i: True)), chi_so(recs))
    B1 = (f"thô {pct(dem(recs, tho))} · đã xử lý {pct(dem(recs, xl))}", A[1])
    del ctx, recs
    gc.collect()
    ctx = F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS, drop_real_src=XL)
    recs = run(ctx)
    giu = [r for r in recs if src.get(r["id"], str(ctx.items[r["id"]]["meta"].get("source"))) not in XL]
    B2 = (pct(dem(giu, lambda i: True)), chi_so(giu))
    Cx = (pct(dem(recs, xl)), chi_so([r for r in recs if src.get(r["id"]) in XL]))
    L = [f"# Số tiếng Anh — EDACC / VoxPopuli = tệp thật đã qua xử lý; OOF {a.bound}; kênh 03 {a.f03:.2%}/kênh", "",
         "| dòng | vu oan 03 trên tệp thật | Req 1 | Req 2 | Req 3 | Req 4 | 7a | 7b |", "|---|---|---|---|---|---|---|---|"]
    for lab, (fa, m) in (("(a) toàn bộ", A), ("(b1) giữ ngưỡng (a), tách vu oan", B1), ("(b2) chặt như VSS: bỏ EDACC / VoxPopuli", B2),
                         ("(c) riêng EDACC / VoxPopuli ở ngưỡng (b2)", Cx)):
        L.append(f"| {lab} | {fa} | " + " | ".join(f"{m[k]:.3f}" for k in KEYS) + " |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8", newline="\n").write(txt)


if __name__ == "__main__":
    main()
