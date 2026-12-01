# -*- coding: utf-8 -*-
"""MỞ TEST hàng vang (RT60) trên `p1_vang_v7` (NHAT_KY 2.99 C; chạy MỘT lần), dùng chính `vaudit/cond.py` đã cài X2-RT60.
Mốc so trên cùng tệp: E0 (bộ phân loại vang cũ trong cond_models.joblib) · gbm_F1 (đóng băng 2.48) · X2 khớp lại (mô phỏng, phải trùng bản cài).

  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v7vang.py ds     (danh sách tệp cho xlsr_gpu.py vec <ds>)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v7vang.py kiem   (phủ ô + Spearman(RT60, C50 Brouhaha): kiểm nhãn, không chấm bộ đo)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v7vang.py tom    (MỞ TEST → _kiem/MO_TEST_V7_VANG.md; không ghi đè)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import huan_luyen as H  # noqa: E402
import mo_test_v5_vang as MV  # noqa: E402
import mo_test_v6vang as M6  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import V6, pct  # noqa: E402

BO = M6.BO = "p1_vang_v7"
K = M6.K = os.path.join(V6, BO, "_kiem")
DS = M6.DS = os.path.join(K, "e_ds_tep_v7vang.json")
MD = os.path.join(K, "MO_TEST_V7_VANG.md")


def cai(files: list) -> np.ndarray:
    """RT60 ước bằng mã sản phẩm đã cài (cond.assess → measures rt60_uoc_s)."""
    sys.path.insert(0, X.ROOT)
    from vaudit import cond
    assert os.path.exists(cond.PATH_RT60), "chưa cài cond_rt60.joblib"
    Vt = X.vec(BO)
    out = []
    for f in files:
        M, W, _ = cond.assess(Vt[f])
        assert ("phòng vang" in W) == (M["rt60_uoc_s"] > cond.NGUONG_RT60), f
        out.append(M["rt60_uoc_s"])
    return np.array(out)


def e0(files: list) -> np.ndarray:
    """Bộ phân loại vang cũ (điểm > thr_warn) → 2,0 / 0,0 để dùng chung bảng."""
    sys.path.insert(0, X.ROOT)
    from vaudit import cond
    Vt = X.vec(BO)
    s = cond.score_many("vang", np.stack([Vt[f] for f in files]))
    return np.where(s > cond.thr("vang", "thr_warn"), 2.0, 0.0)


def hd(da: dict, p: dict) -> tuple:
    """Cổng HĐ (2.99 C): bắt mỗi ngôn ngữ ≥ 90 %, Wilson cận dưới gộp ≥ 80 %, cảnh báo oan (vang ≤ 1,0 + goc, không biên) ≤ 5 %."""
    bat = [f for f, v in da.items() if v["mong_doi"] == "canh_bao" and not v["bien"]]
    oan = [f for f, v in da.items() if v["mong_doi"] == "accept" and not v["bien"]]
    k, n, z = sum(p[f] > 1.0 for f in bat), len(bat), 1.96
    q = k / n
    lb = (q + z * z / (2 * n) - z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n))) / (1 + z * z / n)     # Wilson cận dưới
    lang = {lg: [f for f in bat if da[f]["lang"] == lg] for lg in ("vi", "en")}
    per = {lg: sum(p[f] > 1.0 for f in v) / len(v) for lg, v in lang.items()}
    o = sum(p[f] > 1.0 for f in oan) / len(oan)
    ok = all(x >= 0.9 for x in per.values()) and lb >= 0.8 and o <= 0.05
    return (f"bắt vi {100 * per['vi']:.1f} % · en {100 * per['en']:.1f} % (≥ 90 %) · Wilson cận dưới gộp {100 * lb:.1f} % (≥ 80 %) · "
            f"cảnh báo oan {pct(sum(p[f] > 1.0 for f in oan), len(oan))} (≤ 5 %)"), ok


def tom() -> None:
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè (test chỉ mở một lần)")
    da = M6.dap_an()
    files = sorted(da)
    P = {"X2-RT60 (cond.py đã cài)": cai(files), "X2 khớp lại (mô phỏng)": M6.du_x2(files),
         "gbm_F1": MV.khop_du(files, H.so_do(BO)), "E0 (bộ vang cũ)": e0(files)}
    lech = float(np.abs(P["X2-RT60 (cond.py đã cài)"] - P["X2 khớp lại (mô phỏng)"]).max())
    L = [f"# Mở test hàng vang (RT60) trên `{BO}` (NHAT_KY 2.99 C; chạy một lần)", "",
         f"- {len(files)} tệp ({sum(v['ca'] != 'goc' for v in da.values())} vang, RIR thật BUT ReverbDB chưa dùng + {sum(v['ca'] == 'goc' for v in da.values())} goc).",
         "- Bộ đo chính: `vaudit/cond.py` đã cài X2-RT60 (cấu hình đóng băng 2.51 / 2.99). Cảnh báo khi RT60 ước > 1,0 s.",
         f"- So khớp mã thật với mô phỏng (luật 8): lệch RT60 ước lớn nhất {lech:.2e} s → {'KHỚP' if lech < 1e-4 else '**LỆCH**'}.",
         "- Đáp án = T20 Schroeder đo trên RIR (độc lập với bộ đoán) → cách đếm P1 trùng cách đếm nhóm.", ""]
    for u, p in P.items():
        pd = dict(zip(files, p.tolist()))
        txt, ok = hd(da, pd)
        L += [f"## {u}", ""] + MV.bang(da, pd) + ["", f"- Cổng HĐ: {txt} → **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**", ""]
    L.append("- Cột MAE của E0 không áp dụng (E0 chỉ có cảnh báo có / không).")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(MD.replace(".md", ".jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"file": f, **{u: round(float(P[u][i]), 4) for u in P}, **da[f]}, ensure_ascii=False) + "\n" for i, f in enumerate(files))
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": M6.ds, "kiem": M6.kiem, "tom": tom}[sys.argv[1]]()
