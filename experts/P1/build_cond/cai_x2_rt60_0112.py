# -*- coding: utf-8 -*-
"""Cài X2-RT60 vào sản phẩm (NHAT_KY 2.99 C): khớp đúng như thu_x2_v5vang_3011.py (743 tệp vang + goc v4 dev), lưu vaudit/cond_rt60.joblib.

  .venv/Scripts/python.exe experts/P1/build_cond/cai_x2_rt60_0112.py luu    (ghi vaudit/cond_rt60.joblib; không ghi đè)
  .venv/Scripts/python.exe experts/P1/build_cond/cai_x2_rt60_0112.py khop   (mã thật cond.assess phải tái lập v5 55/55 · 3/134 và tệp thật 30/656)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import huan_luyen as H  # noqa: E402
import mo_test_v5_vang as MV  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import V6, fold  # noqa: E402

OUT = os.path.join(X.ROOT, "vaudit", "cond_rt60.joblib")


def khop_x2():
    da4, M4, V4 = H.dap_an(H.V4), H.so_do(H.V4), X.vec(H.V4)
    fr = sorted(f for f, d in da4.items() if d["rt60"] is not None and f in V4 and f in M4)
    m = X.mo_hinh("X2").fit(np.stack([V4[f] for f in fr]), np.array([da4[f]["rt60"] for f in fr]))
    return m, fr


def luu() -> None:
    import joblib
    import sklearn
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    m, fr = khop_x2()
    joblib.dump({"model": m, "ten": "X2-RT60", "nhat_ky": "NHAT_KY_P1 2.51 / 2.99 C", "bo_hoc": H.V4, "n_hoc": len(fr),
                 "ds_hoc_sha256": hashlib.sha256("\n".join(fr).encode()).hexdigest(), "sklearn": sklearn.__version__,
                 "vector": "XLS-R gộp 6 144 chiều (tầng 8 / 12 / 16), như pipeline.encode"}, OUT)
    print(f"đã lưu {OUT} · học trên {len(fr)} tệp · sklearn {sklearn.__version__}")


def khop() -> None:
    sys.path.insert(0, X.ROOT)
    from vaudit import cond
    m, _ = khop_x2()
    da = MV.dap_an()
    Vt = X.vec(MV.BO)
    files = sorted(f for f in da if f in Vt)
    p_cai = {f: cond.assess(Vt[f])[0]["rt60_uoc_s"] for f in files}
    p_mp = dict(zip(files, m.predict(np.stack([Vt[f] for f in files])).tolist()))
    lech = max(abs(p_cai[f] - round(p_mp[f], 3)) for f in files)
    bat = [f for f, v in da.items() if v["mong_doi"] == "canh_bao" and not v["bien"] and f in Vt]
    oan = [f for f, v in da.items() if v["mong_doi"] == "accept" and not v["bien"] and f in Vt]
    kb, ko = sum(p_cai[f] > 1.0 for f in bat), sum(p_cai[f] > 1.0 for f in oan)
    V = X.vec("p1_tunhien_v1")
    cs = [c for c in json.load(open(os.path.join(V6, "p1_tunhien_v1", "cases.json"), encoding="utf-8"))
          if c["mong_doi"] == "accept" and fold(c["base"]) <= 2 and c["file"] in V]
    kt = sum("phòng vang" in cond.assess(V[c["file"]])[1] for c in cs)
    ok = lech <= 5e-4 and (kb, len(bat), ko, len(oan), kt, len(cs)) == (55, 55, 3, 134, 30, 656)
    print(f"lệch RT60 cài / mô phỏng tối đa {lech:.1e} s · v5 bắt {kb}/{len(bat)} · cảnh báo oan {ko}/{len(oan)} · tệp thật {kt}/{len(cs)} "
          f"(đích 55/55 · 3/134 · 30/656) → {'KHỚP' if ok else 'LỆCH'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"luu": luu, "khop": khop}[sys.argv[1]]()
