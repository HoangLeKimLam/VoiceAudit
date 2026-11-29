# -*- coding: utf-8 -*-
"""P4 - GIAI MA v2 (ban thu cho P0, thu P0 24/10 muc 3): dong ghep LE (mot dinh, rong ~0,5 s) duoc mo rong theo vung cot 4 «doan ghep» (fuse1)
vuot nguong tau va chua dinh (<= 5 s). Khong tao dong moi -> tep bi bao khong doi. G1 (noi dong xoa) bo: do Req 10 xoa = recall xoa, vo tac dung.
decode_file_v2(p, th, dur, tau) = ban cam thang cho P0 (thay detect.decode_file). Quet tau tren OOF: vung phang 0,1-0,2 -> mac dinh 0,15.
Nguong tau: --tau 0.15 (co dinh, chon tren OOF) hoac --tau-q 0.005 (= ngan sach 0,5 %: phan vi 1 - q cua max cot 4 tren tep THAT cung ngon ngu,
fold KHAC, nhu Ctx9.th — goi y cua P0). Patch fuse9.Ctx9.rows03 TRONG TIEN TRINH (khong sua ma P0), roi:
  (1) bao 3 dong (experts/P4/bao_3_dong.py) va (2) Req 10 / 11 tach kenh + 7a / 7b / vu oan cho vi / en.
  python -m experts.P4.giai_ma_v2 --bound gt_p4_fcombo --tau-q 0.005      -> experts/P4/dem/GIAI_MA_V2_<bound>_<tau>.md
  python -m experts.P4.giai_ma_v2 selftest"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from experts.P4 import common as C
from experts.P4.giai_ma_thu import g2_ghep


TAU = 0.15


def decode_file_v2(p: np.ndarray, th: tuple, dur: float, tau: float = TAU, **kw) -> list:
    """= detect.decode_file roi mo dong ghep le theo vung cot 4 >= tau (G2). Cung so dong, cung tep bi bao."""
    from v6.boundary import detect as D
    rows = D.decode_file(p, th, dur, **kw)
    rr = rows[0] if isinstance(rows, tuple) else rows
    rr[:] = [g2_ghep(r, p, dur, tau) if r.get("via") == "ranh_gioi_ghep" else r for r in rr]
    return rows


def patch(tau: float | None, tau_q: float | None):
    """Thay Ctx9.rows03 bang ban v2. Tra ham khoi phuc."""
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        if q not in self._r3:
            t = [self.th(f"b{c}", {i: self.mb[i][c] for i in self.real}, q) for c in (0, 1)]
            t4 = self.th("p4_doan_ghep", {i: float(self.PB[i][:, 4].max()) for i in self.real}, tau_q) if tau_q else None
            out = {}
            for i in self.ids:
                P = self.PB[i]
                dur = len(P) * D.DT
                rows = D.decode_file(P, (self.t(t[0], i), self.t(t[1], i)), dur)
                tv = self.t(t4, i) if t4 else tau
                rows = [g2_ghep(r, P, dur, tv) if r.get("via") == "ranh_gioi_ghep" else r for r in rows]
                for r in rows:
                    c = 0 if r["via"] == "ranh_gioi_ghep" else 1
                    r.update(kind="segment", nm=r["margin"] + self.t(t[c], i))
                out[i] = rows
            self._r3[q] = out
        return self._r3[q]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def dinh_vi(bound: str) -> dict:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4.do_dinh_vi import contrib1011
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS)
    recs = ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"])
    out = {}
    for s, lg in (("v6natvi", "vi"), ("v6naten", "en")):
        rs = [r for r in recs if r["set"] == s]
        S = sum(contrib1011(r) for r in rs)
        m = RC.metrics(rs)
        out[lg] = (S[0] / S[1], S[2] / S[3], S[4] / max(S[5], 1), m.get("7a"), m.get("7b"), m.get("4"), m.get("10"), m.get("11"))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound", default="gt_p4_fcombo")
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--tau-q", dest="tau_q", type=float, default=None)
    a = ap.parse_args()
    from experts.P4 import bao_3_dong as B3
    nhan = f"q{a.tau_q:g}" if a.tau_q else f"tau{a.tau:g}"
    L = [f"# Giai ma v2 (G2) — OOF {a.bound}, ngansach3, nguong doan ghep {nhan}", ""]
    for lab, use in (("v1 (nhu P0)", False), (f"v2 {nhan}", True)):
        undo = patch(a.tau, a.tau_q) if use else (lambda: None)
        try:
            tmp = os.path.join(C.DEM, f".gm_v2_{nhan}_{use}.md")
            sys.argv = ["bao_3_dong", "--bound", a.bound, "--out", tmp]
            B3.main()
            bang = [l for l in open(tmp, encoding="utf-8").read().splitlines() if l.startswith("|")]
            dv = dinh_vi(a.bound)
        finally:
            undo()
        L += [f"## {lab}", "", "### 3 dong tieng Viet", ""] + bang + ["", "### Dinh vi tach kenh", "",
              "| lang | Req10 ghep | Req10 xoa | Req11 IoU ghep | 7a | 7b | Req 4 | Req 10 | Req 11 |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {lg} | " + " | ".join(f"{v:.3f}" for v in dv[lg]) + " |" for lg in ("vi", "en")] + [""]
        print("\n".join(L[-8:]), flush=True)
    p = os.path.join(C.DEM, f"GIAI_MA_V2_{a.bound}_{nhan}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("->", p)


def selftest() -> None:
    p = np.zeros((300, 6), np.float32)
    p[150:200, 4] = 0.9; p[152, 0] = 0.95
    r = g2_ghep({"start": 2.79, "end": 3.29, "via": "ranh_gioi_ghep"}, p, 6.0, 0.5)
    assert abs(r["start"] - 3.0) < 0.05 and abs(r["end"] - 4.0) < 0.05
    r2 = g2_ghep({"start": 2.79, "end": 3.29, "via": "ranh_gioi_ghep"}, p, 6.0, 0.95)     # nguong cao hon vung -> giu nguyen
    assert r2["start"] == 2.79
    from v6.boundary import detect as D
    th = (0.5, 0.5)
    a, b = D.decode_file(p, th, 6.0), decode_file_v2(p, th, 6.0, 0.5)
    assert len(a) == len(b) and all(x["via"] == y["via"] for x, y in zip(a, b))
    print("giai_ma_v2 selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
