# -*- coding: utf-8 -*-
"""Hàng 21 RT60 (NHAT_KY 2.53): X2-RT60 (2.51; XLS-R gộp → PCA 64 → Ridge, khớp v4 dev) đo trên `p1_dieukien_v5` hàng vang.
v5 ĐÃ MỞ → mọi số ở đây là **lạc quan** (Huấn 30/11: được dùng lại bộ cũ, ghi «lạc quan»).
Cổng (2.53, chốt trước): bắt (vang > 1,0 s, không biên) ≥ 80 % VÀ cảnh báo oan (vang ≤ 1,0 s + goc, không biên) ≤ 5 %.
Báo kèm: tỉ lệ tệp thật p1_tunhien_v1 dev (nhận) bị cảnh báo «phòng vang», E0 (cond.py) so với X2.

  .venv/Scripts/python.exe experts/P1/build_cond/thu_x2_v5vang_3011.py      → .tmp_v6/results/THU_X2_V5VANG_3011.md (không ghi đè)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mo_test_v5_vang as MV  # noqa: E402
import mo_test_v6vang as M6  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import V6, fold, pct  # noqa: E402

OUT = os.path.join(X.ROOT, ".tmp_v6", "results", "THU_X2_V5VANG_3011.md")


def that(m) -> list:
    """Tệp thật p1_tunhien_v1 dev, đáp án nhận: số tệp bị cảnh báo «phòng vang» theo E0 (cond.py) và theo X2 (> 1,0 s)."""
    sys.path.insert(0, X.ROOT)
    from vaudit import cond
    V = X.vec("p1_tunhien_v1")
    cs = [c for c in json.load(open(os.path.join(V6, "p1_tunhien_v1", "cases.json"), encoding="utf-8"))
          if c["mong_doi"] == "accept" and fold(c["base"]) <= 2 and c["file"] in V]
    fs = [c["file"] for c in cs]
    e0 = sum("phòng vang" in cond.assess(V[f])[1] for f in fs)
    x2 = int((m.predict(np.stack([V[f] for f in fs])) > MV.NGUONG).sum())
    return [f"| tệp thật p1_tunhien_v1 dev (nhận), cảnh báo «phòng vang» | {pct(e0, len(fs))} | {pct(x2, len(fs))} |"]


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    da = MV.dap_an()
    files = sorted(da)
    Vt = X.vec(MV.BO)
    files = [f for f in files if f in Vt]
    import huan_luyen as H
    da4, M4, V4 = H.dap_an(H.V4), H.so_do(H.V4), X.vec(H.V4)
    fr = sorted(f for f, d in da4.items() if d["rt60"] is not None and f in V4 and f in M4)
    m = X.mo_hinh("X2").fit(np.stack([V4[f] for f in fr]), np.array([da4[f]["rt60"] for f in fr]))
    p = dict(zip(files, m.predict(np.stack([Vt[f] for f in files])).tolist()))
    b, o, ok = M6.dat({f: da[f] for f in files}, p)
    L = [f"# Hàng 21: X2-RT60 trên `{MV.BO}` hàng vang — **lạc quan** (v5 đã mở)", "",
         f"- X2 khớp trên {len(fr)} tệp v4 dev (như 2.51); {len(files)} tệp v5 có vector.", ""] + MV.bang({f: da[f] for f in files}, p)
    L += ["", f"- Cổng 2.53: bắt {100 * b:.1f} % (≥ 80 %) · cảnh báo oan {100 * o:.1f} % (≤ 5 %) → **{'ĐẠT' if ok else 'KHÔNG ĐẠT'} (lạc quan)**", "",
          "| tệp | E0 cond.py | X2 |", "|---|---|---|"] + that(m)
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
