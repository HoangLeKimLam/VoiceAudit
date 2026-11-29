# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai: CONG dat truoc (BAO_nen_cuc_bo §9.0) — luat dung nam trong job.
  python .../cong.py --moi gt_p4_<x>_{s}_ns005 --ref gt_p4_kh_fbgm3f3_{s}_ns005 --seeds vft4v [...] --tt <md bao_kv> --tt_moi FBG_X1M --tt_ref FBG_FTBE --ra <tep CONG> --md <md>
G-nat (thuoc cuoi = phan vi higher + tach xoa, A2X @ 0,5 %; cache chung n1113_thuoc_cuoi nhu tc.py): 7a vi TB giam <= 0,005; 7b vi / 7b en TB giam <= 0,01;
  vu oan natvi (vg + v03 vi, tong cac seed) <= +1.
G-tt (bang bao_kv, bo p4_dd_* = dev hop le, KHONG vao cong): (xoa tep dai vi >= +8 diem % HOAC vu oan tep dai vi giam >= 3 tep); khong o nao tut > 2 diem % va > 1 tep;
  vu oan tep that ngoai moi bo tang <= 1 tep.
Ghi <ra> = 'qua' | 'dung <ly do>' (ghi tam roi doi ten)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
O_ = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")


def nat(pat: str, seeds: list) -> dict:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    wx.BAND = (); F9.PHAN_VI, F.TACH_XOA = "higher", True
    out = {}
    for s in seeds:
        b = pat.format(s=s); p = os.path.join(CD, f"cuoi_{b}.json")
        if not os.path.exists(p):
            r = wx.do_bound(b, {"A2X"})
            json.dump({lg: {k: v for k, v in r[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}, open(p, "w"))
        out[s] = json.load(open(p))
    return out


def doc_tt(p: str) -> dict:
    R = {}
    for ln in open(p, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[0].startswith("p4_") and c[2] not in ("0", "1-4"):
            R[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    return R


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--moi", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--tt", required=True); ap.add_argument("--tt_moi", required=True); ap.add_argument("--tt_ref", required=True)
    ap.add_argument("--ra", required=True); ap.add_argument("--md", required=True); a = ap.parse_args()
    M, Rf = nat(a.moi, a.seeds), nat(a.ref, a.seeds)
    g = lambda D, k, lg: np.array([D[s][lg].get(k) or 0 for s in a.seeds], float)  # noqa: E731
    d = lambda k, lg: float((g(M, k, lg) - g(Rf, k, lg)).mean())  # noqa: E731
    vo = float(sum(g(M, k, "vi").sum() - g(Rf, k, "vi").sum() for k in ("vg", "v03")))
    okn = [("7a vi TB giảm ≤ 0,005", d("7a", "vi") >= -0.005, f"{d('7a', 'vi'):+.4f}"), ("7b vi TB giảm ≤ 0,01", d("7b", "vi") >= -0.01, f"{d('7b', 'vi'):+.4f}"),
           ("7b en TB giảm ≤ 0,01", d("7b", "en") >= -0.01, f"{d('7b', 'en'):+.4f}"), ("vu oan natvi vg + v03 vi ≤ +1", vo <= 1, f"{vo:+.0f}")]
    T = doc_tt(a.tt); tut, vu = [], []
    for (bo, ban), v in T.items():
        if ban != a.tt_moi or (bo, a.tt_ref) not in T or bo.startswith("p4_dd_"):
            continue
        r0 = T[(bo, a.tt_ref)]
        for j, nm in enumerate(O_):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            s = f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}"
            if "vu oan" in nm:
                if bo.startswith("p4_that_ngoai_") and v[j][0] - r0[j][0] > 1:
                    vu.append(s)
            elif r0[j][0] / r0[j][1] - v[j][0] / v[j][1] > 0.02 and r0[j][0] - v[j][0] > 1:
                tut.append(s)
    td = lambda ban, j: T[("p4_tepdai_dev_vi", ban)][j]  # noqa: E731
    dx = td(a.tt_moi, 2)[0] / td(a.tt_moi, 2)[1] - td(a.tt_ref, 2)[0] / td(a.tt_ref, 2)[1]; dv = td(a.tt_ref, 3)[0] - td(a.tt_moi, 3)[0]
    okt = [("tệp dài vi: xoá ≥ +8 điểm % HOẶC vu oan giảm ≥ 3 tệp", dx >= 0.08 - 1e-9 or dv >= 3, f"xoá {dx * 100:+.0f} điểm %, vu oan giảm {dv}"),
           ("không ô tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô"), ("vu oan tệp thật ngoài tăng ≤ 1 tệp / bộ", not vu, f"{len(vu)} bộ")]
    dd = [f"- (dev hợp lệ, ngoài cổng) {bo} {ban}: " + ", ".join(f"{nm} {x[0]}/{x[1]}" for nm, x in zip(O_, v) if x) for (bo, ban), v in T.items()
          if bo.startswith("p4_dd_") and ban in (a.tt_moi, a.tt_ref)]
    qua = all(o for _, o, _ in okn + okt)
    L = [f"## Cổng {a.tt_moi} vs {a.tt_ref} (natvi seed {', '.join(a.seeds)}: {a.moi} vs {a.ref})", ""] + [f"- G-nat {k}: {v} {'✅' if o else '❌'}" for k, o, v in okn] + \
        [f"- G-tt {k}: {v} {'✅' if o else '❌'}" for k, o, v in okt] + [f"  - tụt: {x}" for x in tut] + [f"  - vu oan: {x}" for x in vu] + dd + ["", f"⇒ **{'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); open(a.md, "a", encoding="utf-8").write(s + "\n")
    kq = "qua" if qua else "dung " + "; ".join(k for k, o, _ in okn + okt if not o)
    open(a.ra + ".tmp", "w").write(kq + "\n"); os.replace(a.ra + ".tmp", a.ra)


if __name__ == "__main__":
    main()
