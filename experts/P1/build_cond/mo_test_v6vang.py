# -*- coding: utf-8 -*-
"""MỞ TEST hàng vang (RT60) trên `p1_vang_v6` (NHAT_KY 2.52 A; chạy MỘT lần).
Cấu hình đóng băng: X2-RT60 = StandardScaler → PCA 64 → RidgeCV trên vector XLS-R gộp (GPU fp32), khớp trên tệp vang + goc v4 dev (như 2.51).
Mốc so trên cùng tệp: E0 (`cond.py` «phòng vang») · gbm_F1 (đóng băng 2.48). Cảnh báo khi đoán > 1,0 s.

  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v6vang.py ds        (danh sách tệp cho xlsr_gpu.py vec)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v6vang.py kiem      (phủ ô + Spearman(RT60, C50 Brouhaha) trên nhóm vang: kiểm nhãn, không chấm bộ đo)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v6vang.py tom       (MỞ TEST → _kiem/MO_TEST_V6_VANG.md; không ghi đè)
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import huan_luyen as H  # noqa: E402
import mo_test_v5_vang as MV  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import V6, jl  # noqa: E402
from cham_tram import cases_of  # noqa: E402

BO = "p1_vang_v6"
K = os.path.join(V6, BO, "_kiem")
DS, MD = os.path.join(K, "e_ds_tep_v6vang.json"), os.path.join(K, "MO_TEST_V6_VANG.md")


def dap_an() -> dict:
    """Như mo_test_v5_vang.dap_an trên BO."""
    MV.BO = BO
    return MV.dap_an()


def ds() -> None:
    os.makedirs(K, exist_ok=True)
    if os.path.exists(DS):
        raise SystemExit(f"Đã có {DS}")
    json.dump({BO: sorted(cases_of(BO))}, open(DS, "w", encoding="utf-8"))


def kiem() -> None:
    """Phủ ô (≥ 10 tệp, ≥ 5 người) và Spearman(RT60 nhãn, C50 Brouhaha) < −0,5 trên nhóm vang."""
    from scipy.stats import spearmanr
    da = dap_an()
    per = {f: c["base"] for f, c in cases_of(BO).items()}                    # người nói = kênh (base)
    o = collections.defaultdict(list)
    for f, v in da.items():
        o[(v["lang"], "goc" if v["ca"] == "goc" else ("> 1,0 s" if v["rt60"] > 1.0 else "≤ 1,0 s"))].append(f)
    L = ["| ô | tệp | người |", "|---|---|---|"] + [f"| {k[0]} · {k[1]} | {len(v)} | {len({per[f] for f in v})} |" for k, v in sorted(o.items())]
    c50 = {r["file"]: r.get("c50_bh_db") for r in jl(os.path.join(K, "dieu_kien.jsonl"))}
    vg = [f for f, v in da.items() if v["rt60"] is not None and c50.get(f) is not None]
    rho = spearmanr([da[f]["rt60"] for f in vg], [c50[f] for f in vg]).statistic
    L += ["", f"- Spearman(RT60 nhãn, C50 Brouhaha) trên {len(vg)} tệp vang: **{rho:.3f}** (đích < −0,5) → {'ĐẠT' if rho < -0.5 else 'KHÔNG ĐẠT'}",
          f"- Phủ ô: {'ĐẠT' if all(len(v) >= 10 and len({per[f] for f in v}) >= 5 for v in o.values()) else 'THIẾU'}"]
    print("\n".join(L))


def du_x2(files: list) -> np.ndarray:
    """X2-RT60 đóng băng: khớp trên tệp vang + goc v4 dev (đúng tập của thu_h1_xlsr.phan_rt60), dự đoán trên BO."""
    da4, M4, V = H.dap_an(H.V4), H.so_do(H.V4), X.vec(H.V4)
    fr = sorted(f for f, d in da4.items() if d["rt60"] is not None and f in V and f in M4)
    m = X.mo_hinh("X2").fit(np.stack([V[f] for f in fr]), np.array([da4[f]["rt60"] for f in fr]))
    print(f"khớp X2-RT60 trên {len(fr)} tệp v4 dev", flush=True)
    Vt = X.vec(BO)
    return m.predict(np.stack([Vt[f] for f in files]))


def du_e0(files: list) -> np.ndarray:
    """E0 = cond.py: 2,0 nếu có cảnh báo «phòng vang», 0,0 nếu không (chỉ để dùng chung bảng; cột MAE không áp dụng)."""
    sys.path.insert(0, X.ROOT)
    from vaudit import cond
    Vt = X.vec(BO)
    return np.array([2.0 if "phòng vang" in cond.assess(Vt[f])[1] else 0.0 for f in files])


def dat(da: dict, p: dict) -> tuple:
    bat = [f for f, v in da.items() if v["mong_doi"] == "canh_bao" and not v["bien"]]
    oan = [f for f, v in da.items() if v["mong_doi"] == "accept" and not v["bien"]]          # vang ≤ 1,0 s + goc
    b, o = sum(p[f] > 1.0 for f in bat) / len(bat), sum(p[f] > 1.0 for f in oan) / len(oan)
    return b, o, b >= 0.8 and o <= 0.05


def tom() -> None:
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè (test chỉ mở một lần)")
    da = dap_an()
    files = sorted(da)
    P = {"X2-RT60": du_x2(files), "gbm_F1": MV.khop_du(files, H.so_do(BO)), "E0 cond.py": du_e0(files)}
    L = [f"# Mở test hàng vang (RT60) trên `{BO}` (NHAT_KY 2.52 A; chạy một lần)", "",
         f"- {len(files)} tệp ({sum(v['ca'] != 'goc' for v in da.values())} vang, RIR mô phỏng OpenSLR chưa dùng + {sum(v['ca'] == 'goc' for v in da.values())} goc).",
         "- Cấu hình đóng băng trước khi dựng: X2-RT60 (XLS-R gộp → PCA 64 → Ridge, khớp v4 dev). Mốc: gbm_F1, E0. Cảnh báo khi đoán > 1,0 s.",
         "- Đáp án = T20 Schroeder đo trên RIR (độc lập với bộ đoán) → cách đếm P1 trùng cách đếm nhóm.",
         "- Ngưỡng cài (chốt trước): bắt ≥ 80 % và cảnh báo oan (vang ≤ 1,0 s + goc) ≤ 5 %.", ""]
    for u, p in P.items():
        pd = dict(zip(files, p.tolist()))
        b, o, ok = dat(da, pd)
        L += [f"## {u}", ""] + MV.bang(da, pd) + ["", f"- Ngưỡng cài: bắt {100 * b:.1f} % · cảnh báo oan {100 * o:.1f} % → **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**", ""]
    L.append("- Cột MAE của E0 không áp dụng (E0 chỉ có cảnh báo có / không).")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(MD.replace(".md", ".jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"file": f, **{u: round(float(P[u][i]), 3) for u in P}, **da[f]}, ensure_ascii=False) + "\n" for i, f in enumerate(files))
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": ds, "kiem": kiem, "tom": tom}[sys.argv[1]]()
