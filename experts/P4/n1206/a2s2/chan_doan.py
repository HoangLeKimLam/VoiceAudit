# -*- coding: utf-8 -*-
"""06/12 A2S2 chan doan SAU KHI cong dinh gia truot (KHONG dat truoc, khong chon gi): tach 3 nguyen nhan tren tap HOC.
(1) dinh vi: m tai tau = vi tri that (tc / joint) thay vi tau_hat; (2) do dai phia: W = 100 / 50 ms; (3) «lang» co tuan hoan: khung 30 ms giua cho noi rut lang.
Rut lang vi (natvi, 311 cho noi duoc cong, Z0 lay tu log chon) + moi xoa natvi vi goc khong VSS (vi tri that = meta joint).
  python chan_doan.py   (kho goc, CPU vai chuc giay)"""
import json
import os
import pickle
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a2s2 as M  # noqa: E402

Z0 = {0: 4.25, 1: 4.25, 2: 4.2890625, 3: 4.25, 4: 3.939453125}      # = log 9f_a2s2_03_chon
sys.path.insert(0, M.A.LC)
import cuc_bo as CB  # noqa: E402


def m_w(w, tau, W):
    W0 = M.W_; M.W_ = W
    try:
        return M.huu_thanh(w, tau)
    finally:
        M.W_ = W0


def giua(w, t):
    x, sr, t0 = M._doan(w, t - 0.015, t + 0.015)
    return M.tuan_hoan(x, sr) if len(x) >= int(0.03 * sr) - 1 else -1.0


def khe(w, t):
    """do dai chuoi khung 10 ms < nguong_lang (e2_sua_thuoc) chua t, giay."""
    from experts.P4 import e2_sua_thuoc as E2
    x, sr = sf.read(w, dtype="float64"); x = x.mean(1) if x.ndim > 1 else x
    e = E2.db10(x); thr = E2.nguong_lang(e); j = int(t * 100)
    if not (0 <= j < len(e)) or e[j] >= thr:
        return 0.0
    a = b = j
    while a > 0 and e[a - 1] < thr:
        a -= 1
    while b + 1 < len(e) and e[b + 1] < thr:
        b += 1
    return (b - a + 1) / 100


def bang(ten, rows):
    """rows: (m_tauhat100, m_that100, m_that50, giua, khe|None)."""
    a = np.asarray([r[:4] for r in rows], float); L = [f"#### {ten} (n = {len(rows)})", "", "| ρ | τ̂, W 100 (bản) | vị trí thật, W 100 | vị trí thật, W 50 | khung giữa chỗ nối ≥ ρ |", "|---|---|---|---|---|"]
    for x in M.RHOS:
        L.append(f"| {x} | {np.mean(a[:, 0] >= x):.2f} | {np.mean(a[:, 1] >= x):.2f} | {np.mean(a[:, 2] >= x):.2f} | {np.mean(a[:, 3] >= x):.2f} |")
    k = [r[4] for r in rows if r[4] is not None]
    if k:
        k = np.asarray(k); L += ["", f"Khe lặng năng lượng còn lại quanh chỗ nối (s): trung vị {np.median(k):.3f}, p25 {np.percentile(k, 25):.3f}, p75 {np.percentile(k, 75):.3f}; "
                                 f"< 0,2 s: {np.mean(k < 0.2):.2f}; = 0 (chỗ nối không nằm trong khung lặng): {np.mean(k == 0):.2f}"]
    return L + [""]


def main() -> None:
    from experts.P4 import common as C
    R, Zr = json.load(open(M.A.RLJ)), pickle.load(open(M.A.RLZ, "rb")); rl = []
    for r in R:
        if not r["vi"] or r["id"].startswith("p4hm"):
            continue
        rs = [{"hop": h, "z": z} for _, _, h, z in Zr[r["id"]]]
        if CB.zloc(rs, r["tc"] - 0.5, r["tc"] + 0.5) - Z0[r["fold"]] <= 0:
            continue
        w, tc = r["wav"], r["tc"]; th = M.dinh_vi(rs, tc)
        rl.append((m_w(w, th, 0.10), m_w(w, tc, 0.10), m_w(w, tc, 0.05), giua(w, tc), khe(w, tc)))
    it = C.items_nat(); nat = []
    for i in sorted(it):
        v = it[i]
        if v["real"] or v["meta"].get("lang") != "vi" or v["meta"].get("source") == "vss" or v.get("cfg") not in (None, "goc"):
            continue
        for x in C.joints2(v["meta"])[1]:
            nat.append((np.nan, m_w(v["wav"], x, 0.10), m_w(v["wav"], x, 0.05), giua(v["wav"], x), None))
        if len(nat) >= 800:
            break
    L = ["## Chẩn đoán sau khi trượt (KHÔNG đặt trước, không chọn gì; `chan_doan.py`)", "",
         "Tỉ lệ «trong lời» (m ≥ ρ). Rút lặng: muốn THẤP. Mối xoá: muốn CAO.", ""]
    L += bang("rút lặng vi, được cộng lưới", rl) + bang("mối xoá natvi vi (gốc không VSS, 800 mối đầu theo id), vị trí thật = meta joint; cột τ̂ không đo", nat)
    print("\n".join(L))


if __name__ == "__main__":
    main()
