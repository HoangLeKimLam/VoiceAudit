# -*- coding: utf-8 -*-
"""P4 - GIAI MA THU cho dong 03 (de xuat lanes/DE_XUAT/2310_P4_giai-ma-moc.md): boc detect.decode_file TRONG TIEN TRINH DO (khong sua ma P0),
chi DINH HINH LAI dong (khong tao dong moi -> tep bi bao khong doi, vu oan 03 giu nguyen), do Req 10 / 11 tach ghep / xoa + 7a / 7b / vu oan / Req 4.
  v1   : nhu P0 (dong ghep = cap dinh <= 5 s, le -> +-0,25 s; dong xoa +-0,25 s)
  G1   : dong xoa = vung quanh dinh co diem >= 1/2 dinh, toi thieu +-0,25 s, toi da +-0,5 s (Scope: vung <= 1 s chua moi noi)
  G2   : dong ghep LE (mot dinh) -> mo rong theo vung cot 4 (doan ghep) >= tau chua dinh (<= 5 s); dong cap giu nguyen
  G2b  : dong ghep LE -> ghep cap voi dinh ghep thu hai trong 5 s neu cao >= a x nguong (a = 0,5)
  python -m experts.P4.giai_ma_thu [--tag gt_p4_fcombo] [--tau 0.3 0.5 0.7]   -> experts/P4/dem/GIAI_MA_THU_<tag>.md
  python -m experts.P4.giai_ma_thu selftest"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C

DT = 0.02


def vung(mask: np.ndarray, t: int) -> tuple | None:
    """doan lien tuc cua mask chua chi so t -> (a, b) chi so khung [a, b) hoac None (ham thuan)."""
    if t < 0 or t >= len(mask) or not mask[t]:
        return None
    a = t
    while a > 0 and mask[a - 1]:
        a -= 1
    b = t + 1
    while b < len(mask) and mask[b]:
        b += 1
    return a, b


def g1_xoa(row: dict, p: np.ndarray, dur: float) -> dict:
    """mo rong dong xoa theo do rong dinh (>= 1/2 dinh), +-0,25 .. +-0,5 s quanh dinh."""
    a0, b0 = int(row["start"] / DT), max(int(row["start"] / DT) + 1, int(np.ceil(row["end"] / DT)))
    t = a0 + int(np.argmax(p[a0:b0, 1]))
    tc = (t + 0.5) * DT
    v = vung(p[:, 1] >= 0.5 * p[t, 1], t)
    s, e = (v[0] * DT, v[1] * DT) if v else (tc, tc)
    s, e = max(min(s, tc - 0.25), tc - 0.5), min(max(e, tc + 0.25), tc + 0.5)
    return {**row, "start": max(0.0, s), "end": min(dur, e)}


def g2_ghep(row: dict, p: np.ndarray, dur: float, tau: float) -> dict:
    """dong ghep le (rong ~0,5 s) -> vung cot 4 >= tau chua dinh (<= 5 s)."""
    if row["end"] - row["start"] > 0.55:
        return row
    a0, b0 = int(row["start"] / DT), max(int(row["start"] / DT) + 1, int(np.ceil(row["end"] / DT)))
    t = a0 + int(np.argmax(p[a0:b0, 0]))
    m = p[:, 4] >= tau
    for tt in range(max(0, t - 15), min(len(m), t + 16)):              # vung chua dinh hoac sat dinh (+-0,3 s)
        v = vung(m, tt)
        if v:
            s, e = min(v[0], t) * DT, max(v[1], t + 1) * DT
            if e - s <= 5.0:
                return {**row, "start": max(0.0, s), "end": min(dur, e)}
            break
    return row


def g2b_ghep(rows: list, p: np.ndarray, th: tuple, dur: float, a: float = 0.5) -> list:
    """dong ghep le -> ghep cap voi dinh ghep phu trong 5 s (cao >= a * nguong, cach >= 0,3 s)."""
    pk, pr = find_peaks(p[:, 0].astype(float), height=a * th[0], distance=15)
    out = []
    for r in rows:
        if r.get("via") == "ranh_gioi_ghep" and r["end"] - r["start"] <= 0.55:
            tc = (r["start"] + r["end"]) / 2
            cand = [(h, (k + 0.5) * DT) for k, h in zip(pk, pr["peak_heights"]) if 0.3 <= abs((k + 0.5) * DT - tc) <= 5.0]
            if cand:
                _, t2 = max(cand)
                r = {**r, "start": min(tc, t2), "end": max(tc, t2)}
        out.append(r)
    return out


def boc(orig, mode: str, tau: float):
    def decode_file(p, th, dur, with_warn=False):
        res = orig(p, th, dur, with_warn=with_warn)
        rows, warn = (res if with_warn else (res, None))
        P, parts = np.asarray(p, np.float32), set(mode.split("+"))
        if "G1" in parts:
            rows = [g1_xoa(r, P, dur) if r.get("via") == "ranh_gioi_xoa" else r for r in rows]
        if "G2" in parts:
            rows = [g2_ghep(r, P, dur, tau) if r.get("via") == "ranh_gioi_ghep" else r for r in rows]
        if "G2b" in parts:                                              # sau G2: chi dong ghep con le moi ghep cap voi dinh phu
            rows = g2b_ghep(rows, P, th, dur)
        return (rows, warn) if with_warn else rows
    return decode_file


def do(tag: str, mode: str, tau: float) -> dict:
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import contrib1011
    orig = D.decode_file
    D.decode_file = boc(orig, mode, tau) if mode != "v1" else orig
    try:
        ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS)
        recs = ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"])
    finally:
        D.decode_file = orig
    out = {}
    for s, lg in (("v6natvi", "vi"), ("v6naten", "en")):
        rs = [r for r in recs if r["set"] == s]
        m = RC.metrics(rs)
        S = sum(contrib1011(r) for r in rs)
        real = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
        fa = sum(any(RC.row_type(x) in ("ghep", "xoa") for x in r["rows"]) for r in real)
        out[lg] = {"10g": S[0] / S[1], "10x": S[2] / S[3], "11g": S[4] / max(S[5], 1), "7a": m.get("7a"), "7b": m.get("7b"), "fa": f"{fa}/{len(real)}", "4": m.get("4")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gt_p4_fcombo")
    ap.add_argument("--tau", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--che-do", dest="che_do", nargs="+", default=None, help="vd v1 G2+G2b (mac dinh: luoi day du)")
    a = ap.parse_args()
    runs = ([("v1", 0.0)] + [(m, t) for m in a.che_do if m != "v1" for t in (a.tau if "G2" in m.split("+") else [0.0])]) if a.che_do else \
        [("v1", 0.0), ("G1", 0.0), ("v1+G2b", 0.0), ("G1+G2b", 0.0)] + [(f"v1+G2", t) for t in a.tau] + [(f"G1+G2", t) for t in a.tau]
    L = [f"# Giai ma thu — OOF {a.tag}, ngansach3 (chi dinh hinh lai dong, khong tao dong moi)", "",
         "| che do | tau | vi Req10 ghep | vi Req10 xoa | vi Req11 ghep | vi 7a | vi 7b | vi vu oan 03 | en Req10 ghep | en Req10 xoa | en Req11 ghep | en 7a | en 7b | en vu oan 03 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, tau in runs:
        o = do(a.tag, mode, tau)
        f = lambda lg: " | ".join(f"{o[lg][k]:.3f}" if not isinstance(o[lg][k], str) else o[lg][k] for k in ("10g", "10x", "11g", "7a", "7b", "fa"))   # noqa: E731
        L.append(f"| {mode} | {tau:g} | {f('vi')} | {f('en')} |")
        print(L[-1], flush=True)
    L += ["", "tau chon tren chinh OOF nay (luat 2 cho phep) -> so cua tau tot nhat hoi lac quan. Chi tieu: Req 10 >= 0,78, Req 11 >= 0,80."]
    p = os.path.join(C.DEM, f"GIAI_MA_THU_{a.tag}{'_' + '-'.join(a.che_do) if a.che_do else ''}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("->", p)


def selftest() -> None:
    m = np.array([0, 1, 1, 1, 0, 1], bool)
    assert vung(m, 2) == (1, 4) and vung(m, 0) is None and vung(m, 5) == (5, 6)
    p = np.zeros((300, 6), np.float32)
    p[100:120, 1] = 0.8; p[110, 1] = 0.95                                  # dinh xoa rong 0,4 s
    r = g1_xoa({"start": 2.0, "end": 2.5, "via": "ranh_gioi_xoa"}, p, 6.0)
    assert abs(r["start"] - 1.96) < 0.05 and abs(r["end"] - 2.46) < 0.05 + 0.2
    p[150:200, 4] = 0.9; p[152, 0] = 0.95
    r2 = g2_ghep({"start": 2.79, "end": 3.29, "via": "ranh_gioi_ghep"}, p, 6.0, 0.5)
    assert abs(r2["start"] - 3.0) < 0.05 and abs(r2["end"] - 4.0) < 0.05
    print("giai_ma_thu selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
