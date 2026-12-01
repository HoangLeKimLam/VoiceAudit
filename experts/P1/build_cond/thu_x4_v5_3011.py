# -*- coding: utf-8 -*-
"""Hàng 13 (NHAT_KY 2.55): X4 (2.52 B, mốc 0,528 đóng băng) trên `p1_dieukien_v5` — **lạc quan** (v5 đã mở). Cùng bảng với MO_TEST_V5.md
(E0 = cond.py, E2 = mlp_F1 VÀ S2) trên cùng tệp, để so công bằng. Không chỉnh t trên v5.

  .venv/Scripts/python.exe experts/P1/build_cond/thu_x4_v5_3011.py      → .tmp_v6/results/THU_X4_V5_3011.md (không ghi đè)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import mo_test_v5 as M5  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
import thu_h1b_snr as B  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl  # noqa: E402
from cham_tram import cases_of  # noqa: E402

OUT = os.path.join(X.ROOT, ".tmp_v6", "results", "THU_X4_V5_3011.md")
T_CHOT = 0.528                                          # mốc 2.52 B (đóng băng); kiểm lại khi dựng


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    da4, V, tr, ev = X.du_lieu()
    cn, MN = cases_of(NAT), C.gop(NAT)
    share = C.share_that(MN, [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2])
    e0v4, e2v4 = X.e0_of(H.V4), X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0v4 and f in e2v4]
    T4 = B.moc(B.oof_cls(tr, ev, da4, V), ev, da4, share, False)
    assert abs(T4 - T_CHOT) < 5e-4, f"mốc dựng lại {T4:.4f} ≠ 0,528 của 2.52 B"
    m4 = B.khop_cls([f for f in tr if not da4[f]["bien"]], {f: da4[f]["snr"] < 10 for f in tr}, V)
    da = M5.dap_an()
    V5 = X.vec(M5.BO)
    e0 = {r["file"]: any("ồn quá" in x for x in r["ly_do"]) for r in jl(os.path.join(M5.K, "cond_nhom_gpu_2611.jsonl"))}
    du_: dict = {}
    for r in jl(M5.DU):
        du_.setdefault(r["uv"], {})[r["file"]] = r["du"]
    files = sorted(f for f in da if f in V5 and f in e0 and f in du_["mlp_F1"])
    assert len(files) == len(da), (len(files), len(da))
    s = B.diem_cls(m4, np.stack([V5[f] for f in files]))
    res = {"X4": {f: bool(v > T4) for f, v in zip(files, s)}, "E0": {f: e0[f] for f in files},
           "E2": {f: max(du_["mlp_F1"][f], du_["S2"][f]) < 10 for f in files}}
    L = [f"# Hàng 13: X4 (mốc {T4:.3f}, đóng băng) trên `{M5.BO}` — **lạc quan** (v5 đã mở; NHAT_KY 2.55)", "",
         f"- {len(files)} tệp. X4 khớp trên v4 + v4b fold 0–2 (như 2.52 B); E0 = cond.py; E2 = mlp_F1 VÀ S2 (như MO_TEST_V5.md).",
         "- Cổng 2.55 trên v5: (a*) ≤ 2 % VÀ bắt rõ ≤ 5 dB ≥ 80 %.", ""]
    tom_all = None
    for ten, keep in (("Cả bộ", lambda f: True), ("Bỏ tệp nền DEMAND (nền đã thấy ở bộ học)", lambda f: not da[f]["demand"])):
        d = {f: v for f, v in da.items() if keep(f)}
        rr = {u: {f: v for f, v in r.items() if f in d} for u, r in res.items()}
        Lb, tom = H.bang_snr(rr, d, share)
        tom_all = tom_all or tom
        L += [f"## {ten} ({len(d)} tệp)", ""] + Lb + [""]
    L += ["## Theo loại nền: chặn oan ≥ 10 dB / bắt tệp 04", "", "| loại | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for lo in sorted({v["ca"].split(".")[0] for v in da.values()}):
        hl = [f for f in files if da[f]["ca"].split(".")[0] == lo and not da[f]["bien"] and da[f]["snr"] >= 10 and not da[f]["is04"]]
        vp = [f for f in files if da[f]["ca"].split(".")[0] == lo and da[f]["is04"]]
        L.append(f"| {lo} | " + " | ".join(f"{sum(r[f] for f in hl)}/{len(hl)} · {sum(r[f] for f in vp)}/{len(vp)}" for r in res.values()) + " |")
    a, ro = tom_all["X4"]["a_star"], tom_all["X4"]["ro"]
    ok = a <= 0.02 and ro[1] and ro[0] / ro[1] >= 0.8
    L += ["", f"- **Cổng 2.55 trên v5 (cả bộ): (a*) {100 * a:.1f} % · bắt rõ {ro[0]}/{ro[1]} = {100 * ro[0] / max(ro[1], 1):.1f} % → "
          f"{'ĐẠT' if ok else 'KHÔNG ĐẠT'} (lạc quan)**"]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
