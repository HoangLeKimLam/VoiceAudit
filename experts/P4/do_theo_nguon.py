# -*- coding: utf-8 -*-
"""P4 - T4.1 / T4.2 theo NGUON loi ghep: % thao tac ghep (thay / chen) bat dung (req_check.edit_detected) theo
donor_where (cung_ban_ghi / ban_ghi_khac) x muc (thuong / ky / vung / da thao tac) x ngon ngu, nen fuse1 vs arm, ngansach3, Wilson 95 %.
Ghi chu: trong natvi / naten moi ca ghep deu CUNG NGUOI (meta.person cua tep cho = tep nhan) -> truc «khac nguoi» chua co du lieu.
  python -m experts.P4.do_theo_nguon [--arm gt_p4_fcombo]   -> experts/P4/dem/THEO_NGUON_<arm>.md
  python -m experts.P4.do_theo_nguon selftest"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

from experts.P4 import common as C


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """khoang tin cay Wilson 95 % cua k / n (ham thuan)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def muc(kind: str) -> str:
    return "da_thao_tac" if kind.startswith("da_") else "ky" if kind.endswith("_ky") else "vung" if kind.endswith("_vung") else "thuong"


def dem(recs: dict) -> dict:
    """{(lang, op, donor_where, muc): [k, n]} tren thao tac ghep loi that."""
    from v6.natural import req_check as RC
    out = defaultdict(lambda: [0, 0])
    for r in recs.values():
        lang = "vi" if r["set"] == "v6natvi" else "en"
        rows = RC.live_rows(r)
        for e in (r.get("_m") or {}).get("edits", []):
            if e.get("level2") != "03_ghep_giong_that" or e.get("sub") == "cat_bo":
                continue
            k = (lang, e.get("op"), e.get("donor_where", "?"), muc(r["kind"]))
            out[k][1] += 1
            out[k][0] += RC.edit_detected(e, rows)
    return out


def main() -> None:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="gt_p4_fcombo")
    a = ap.parse_args()
    R = {}
    for tag in ("fuse1", a.arm):
        ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS)
        R[tag] = {r["id"]: r for r in ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"])}
    D0, D1 = dem(R["fuse1"]), dem(R[a.arm])
    L = [f"# T4.1 / T4.2 theo nguon loi ghep — fuse1 vs {a.arm} (ngansach3, OOF natvi / naten goc)", "",
         "| lang | thao tac | nguon | muc | n | fuse1 | arm | CI 95 % arm |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted(D1):
        k0, n = D0[k]
        k1, _ = D1[k]
        lo, hi = wilson(k1, n)
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {n} | {k0 / n:.0%} | **{k1 / n:.0%}** | [{lo:.0%}, {hi:.0%}] |")
    # gop theo nguon
    L += ["", "## Gop theo nguon (moi muc)", "", "| lang | nguon | n | fuse1 | arm | CI 95 % arm |", "|---|---|---|---|---|---|"]
    g0, g1 = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for k, (kk, n) in D0.items():
        g0[(k[0], k[2])][0] += kk; g0[(k[0], k[2])][1] += n
    for k, (kk, n) in D1.items():
        g1[(k[0], k[2])][0] += kk; g1[(k[0], k[2])][1] += n
    for k in sorted(g1):
        (k0, n), (k1, _) = g0[k], g1[k]
        lo, hi = wilson(k1, n)
        L.append(f"| {k[0]} | {k[1]} | {n} | {k0 / n:.0%} | **{k1 / n:.0%}** | [{lo:.0%}, {hi:.0%}] |")
    L += ["", "Truc «khac nguoi» (T4.1): CHUA CO du lieu — moi ca ghep trong natvi / naten lay doan cho cua cung meta.person."]
    p = os.path.join(C.DEM, f"THEO_NGUON_{a.arm}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert muc("ghep_thay_ky") == "ky" and muc("da_hai_cho") == "da_thao_tac" and muc("ghep_chen") == "thuong"
    print("do_theo_nguon selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
