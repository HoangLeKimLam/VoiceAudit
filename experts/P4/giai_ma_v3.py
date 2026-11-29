# -*- coding: utf-8 -*-
"""P4 - GIAI MA v3 (de xuat cho P0; mo rong G2 cua giai_ma_v2): dong ghep le (rong ~0,5 s)
  (1) G2: mo theo vung cot 4 «doan ghep» >= tau chua dinh (<= 5 s);
  (2) du phong G2b (--cap a): khong co vung -> ghep cap voi dinh ghep phu cao >= a * nguong ghep, cach 0,3-5 s (doan dan co HAI moi noi);
  (3) bam mep (--bam r): moi mep cua vung keo ve dinh cot ghep cao nhat trong +-r giay neu dinh >= 0,5 * nguong.
Khong tao dong moi, khong bo dong -> tep bi bao / vu oan KHONG doi. Chon tham so tren OOF natvi / naten (nhu G2).
  python -m experts.P4.giai_ma_v3 quet           -> experts/P4/dem/GIAI_MA_V3_QUET.md (luoi nho, song song)
  python -m experts.P4.giai_ma_v3 bao --tau 0.15 --cap 0.5 --bam 0.2   -> 3 dong + dinh vi cua mot cau hinh
  python -m experts.P4.giai_ma_v3 selftest"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C
from experts.P4.giai_ma_thu import vung

DT = C.DT


def g3_ghep(row: dict, p: np.ndarray, dur: float, th_g: float, tau: float, cap: float | None, bam: float,
            gan: float | None = None, lech: bool = False, rong: float | None = None, capho: float | None = None) -> dict:
    """mot dong ghep le -> vung (ham thuan tren dau vao).
    gan: cap GAN cho doan dan ngan — dinh ghep thu hai cach 0,1-1 s, cao >= gan * nguong; lech: khong cap duoc thi dich dong
    (giu do rong) ve phia co tong cot 4 «doan ghep» lon hon (doan dan nam han mot phia cua moi noi).
    (09/11) rong: dong KHONG cap / vung duoc -> dinh ± rong giay (thay ±0,25 s cua P0; doan dan rat ngan chiem duoi IoU);
    capho: cap du phong (cap) chi nhan khi trung binh cot 4 giua hai dinh >= capho (tranh cap nham dinh xa)."""
    if row["end"] - row["start"] > 0.55:
        return row
    a0, b0 = int(row["start"] / DT), max(int(row["start"] / DT) + 1, int(np.ceil(row["end"] / DT)))
    t = a0 + int(np.argmax(p[a0:b0, 0]))
    s = e = None
    m = p[:, 4] >= tau
    for tt in range(max(0, t - 15), min(len(m), t + 16)):
        v = vung(m, tt)
        if v:
            s_, e_ = min(v[0], t), max(v[1], t + 1)
            if (e_ - s_) * DT <= 5.0:
                s, e = s_, e_
            break
    if s is None and cap is not None:                                     # du phong: cap voi dinh ghep phu
        pk, pr = find_peaks(p[:, 0].astype(float), height=cap * th_g, distance=15)
        c = [(h, k) for k, h in zip(pk, pr["peak_heights"]) if 15 <= abs(k - t) <= int(5.0 / DT)]
        if c:
            k2 = max(c)[1]
            if capho is None or float(p[min(t, k2):max(t, k2) + 1, 4].mean()) >= capho:
                s, e = min(t, k2), max(t, k2) + 1
    if s is None and gan is not None:                                     # cap gan: doan dan ngan (< 1 s)
        lo, hi = max(0, t - int(1.0 / DT)), min(len(p), t + int(1.0 / DT) + 1)
        c = [(p[k, 0], k) for k in range(lo, hi) if abs(k - t) >= int(0.1 / DT) and p[k, 0] >= gan * th_g
             and (k == 0 or p[k, 0] >= p[k - 1, 0]) and (k + 1 >= len(p) or p[k, 0] >= p[k + 1, 0])]
        if c:
            k2 = max(c)[1]
            s, e = min(t, k2), max(t, k2) + 1
    if s is None and lech:                                                # dich ve phia co doan ghep
        w = max(1, b0 - a0)
        L_, R_ = float(p[max(0, t - w):t, 4].sum()), float(p[t + 1:t + 1 + w, 4].sum())
        if max(L_, R_) > 1.2 * min(L_, R_) + 1e-6:
            s, e = (max(0, t - w + 1), t + 1) if L_ > R_ else (t, min(len(p), t + w))
            return {**row, "start": max(0.0, s * DT), "end": min(dur, e * DT)}
    if s is None:
        if rong is None:
            return row
        c = (t + 0.5) * DT
        return {**row, "start": max(0.0, c - rong), "end": min(dur, c + rong)}
    if bam > 0:                                                           # keo mep ve dinh cot ghep gan nhat
        r = int(round(bam / DT))
        for side in (0, 1):
            k = s if side == 0 else e - 1
            lo, hi = max(0, k - r), min(len(p), k + r + 1)
            j = lo + int(np.argmax(p[lo:hi, 0]))
            if p[j, 0] >= 0.5 * th_g:
                if side == 0 and j < e - 1:
                    s = j
                elif side == 1 and j > s:
                    e = j + 1
    if (e - s) * DT > 5.0:
        return row
    return {**row, "start": max(0.0, s * DT), "end": min(dur, e * DT)}


def patch(tau: float, cap: float | None, bam: float, gan: float | None = None, lech: bool = False, rong: float | None = None, capho: float | None = None):
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        if q not in self._r3:
            t = [self.th(f"b{c}", {i: self.mb[i][c] for i in self.real}, q) for c in (0, 1)]
            out = {}
            for i in self.ids:
                P = self.PB[i]
                dur = len(P) * D.DT
                tg = self.t(t[0], i)
                rows = D.decode_file(P, (tg, self.t(t[1], i)), dur)
                rows = [g3_ghep(r, P, dur, tg, tau, cap, bam, gan, lech, rong, capho) if r.get("via") == "ranh_gioi_ghep" else r for r in rows]
                for r in rows:
                    c = 0 if r["via"] == "ranh_gioi_ghep" else 1
                    r.update(kind="segment", nm=r["margin"] + self.t(t[c], i))
                out[i] = rows
            self._r3[q] = out
        return self._r3[q]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def mot(cfg: tuple, bound: str = "gt_p4_fcombo") -> tuple:
    from experts.P4.giai_ma_v2 import dinh_vi
    undo = patch(*cfg)
    try:
        return cfg, dinh_vi(bound)
    finally:
        undo()


def quet() -> None:
    from joblib import Parallel, delayed
    grid = [(0.15, 0.5, 0.2, g, l) for g in (None, 0.2, 0.3, 0.5) for l in (False, True)] + [(0.10, 0.5, 0.2, g, l) for g in (0.3,) for l in (False, True)]
    R = Parallel(n_jobs=9)(delayed(mot)(g) for g in grid)
    L = ["# Giai ma v3 — quet tren OOF gt_p4_fcombo (verify_v1), ngansach3", "",
         "| tau | cap (du phong) | bam (s) | vi Req11 IoU ghep | en Req11 IoU ghep | vi Req10 ghep | en Req10 ghep | vi 7a | en 7a | vi Req4 | en Req4 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    L[2] = L[2].replace("| bam (s) |", "| bam (s) | gan | lech |"); L[3] = L[3] + "---|---|"
    for (tau, cap, bam, gan, lech), dv in sorted(R, key=lambda x: -min(x[1]["vi"][2], x[1]["en"][2])):
        L.append(f"| {tau} | {cap} | {bam} | {gan} | {lech} | {dv['vi'][2]:.3f} | {dv['en'][2]:.3f} | {dv['vi'][0]:.3f} | {dv['en'][0]:.3f} | "
                 f"{dv['vi'][3]:.3f} | {dv['en'][3]:.3f} | {dv['vi'][5]:.3f} | {dv['en'][5]:.3f} |")
    p = os.path.join(C.DEM, "GIAI_MA_V3_QUET2.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def bao(tau: float, cap: float | None, bam: float, bound: str = "gt_p4_fcombo", gan: float | None = None, lech: bool = False) -> None:
    from experts.P4 import bao_3_dong as B3
    from experts.P4.giai_ma_v2 import dinh_vi
    nhan = f"tau{tau:g}_cap{cap}_bam{bam:g}_gan{gan}_lech{int(lech)}"
    L = [f"# Giai ma v3 {nhan} — OOF {bound}, ngansach3", ""]
    for lab, use in (("v1 (nhu P0)", False), (f"v3 {nhan}", True)):
        undo = patch(tau, cap, bam, gan, lech) if use else (lambda: None)
        try:
            tmp = os.path.join(C.DEM, f".gm_v3_{nhan}_{use}.md")
            sys.argv = ["bao_3_dong", "--bound", bound, "--out", tmp]
            B3.main()
            bang = [l for l in open(tmp, encoding="utf-8").read().splitlines() if l.startswith("|")]
            dv = dinh_vi(bound)
        finally:
            undo()
        L += [f"## {lab}", "", "### 3 dong tieng Viet", ""] + bang + ["", "### Dinh vi tach kenh", "",
              "| lang | Req10 ghep | Req10 xoa | Req11 IoU ghep | 7a | 7b | Req 4 | Req 10 | Req 11 |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {lg} | " + " | ".join(f"{v:.3f}" for v in dv[lg]) + " |" for lg in ("vi", "en")] + [""]
    p = os.path.join(C.DEM, f"GIAI_MA_V3_{nhan}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    p = np.zeros((500, 5), np.float32)
    p[100, 0] = 0.9; p[180, 0] = 0.8                                      # hai moi cua doan dan 100-180 (1,6 s), cot 4 rong
    row = {"via": "ranh_gioi_ghep", "start": 100 * DT - 0.25, "end": 100 * DT + 0.25}
    assert g3_ghep(row, p, 10.0, 0.9, 0.15, None, 0.0) == row            # khong vung, khong du phong -> giu nguyen
    r = g3_ghep(row, p, 10.0, 0.9, 0.15, 0.5, 0.0)
    assert abs(r["start"] - 100 * DT) < 1e-9 and abs(r["end"] - 181 * DT) < 1e-9, r
    p[95:190, 4] = 0.5                                                   # vung cot 4 lech mep 5 / 9 khung -> bam keo ve dinh
    r = g3_ghep(row, p, 10.0, 0.9, 0.15, None, 0.2)
    assert abs(r["start"] - 100 * DT) < 1e-9 and abs(r["end"] - 181 * DT) < 1e-9, r
    q = np.zeros((500, 5), np.float32); q[100, 0] = 0.9; q[125, 0] = 0.4               # doan dan ngan 0,5 s, dinh thu hai thap
    r = g3_ghep(row, q, 10.0, 0.9, 0.15, 0.5, 0.0, gan=0.3)
    assert abs(r["start"] - 100 * DT) < 1e-9 and abs(r["end"] - 126 * DT) < 1e-9, r
    q2 = np.zeros((500, 5), np.float32); q2[100, 0] = 0.9; q2[101:126, 4] = 0.3        # khong dinh thu hai, doan ghep ben PHAI
    r = g3_ghep(row, q2, 10.0, 0.9, 0.15, None, 0.0, lech=True)
    assert r["start"] >= 100 * DT - 1e-9 and r["end"] > 120 * DT, r
    print("giai_ma_v3 selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["quet", "bao", "selftest"])
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--cap", type=float, default=None)
    ap.add_argument("--bam", type=float, default=0.0)
    ap.add_argument("--gan", type=float, default=None)
    ap.add_argument("--lech", action="store_true")
    a = ap.parse_args()
    {"quet": quet, "bao": lambda: bao(a.tau, a.cap, a.bam, gan=a.gan, lech=a.lech), "selftest": selftest}[a.buoc]()
