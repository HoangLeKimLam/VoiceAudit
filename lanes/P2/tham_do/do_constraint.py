# -*- coding: utf-8 -*-
"""P2 — Req 1 / 2 / 3 / 4 / 5 / 9 cua HE THONG HIEN TAI (v9F, diem F, lencal) tren cac luot e2e GPU fp32 cua P2, bang DUNG ham chi tieu cua
v6.product.e2e_test (contract_metrics: mau so chi gom tep duoc cham; 04 phan tich = bo sot / van o mau so vu oan; macro-F1 bootstrap theo nguoi noi).

Bo do (deu la tap kiem thu cua nhom -> chi bao cao):
  cao cu   scrapevi + scrapeen (tag _p2_scrape_all_gpu): 8 nhom vi + 20 nhom en
  cao moi en  p2x_caoen + p2x_caoensua (tag _p2_caoen3_gpu + _p2_caoensua_gpu): 47 nhom en chua thay (them 14/12)
  cao moi  p2x_caovi (ban goc) + p2x_caovisua (ban sua) (tag _p2_caovi2_gpu + _p2_caovisua2_gpu): 37 nhom vi chua mo hinh nao thay;
           ban sua 02 dung cong cu P2 dung lai (da doi chung, lanes/P2/cao/KET_QUA_BAN_SUA.md)
Req 5 (khu on vo hai khong bi ket toi): tep khu on WebRTC muc <= 2 cua ung dung (nhan 01, kind nen_toan_cuc) khong bi gan 02 / 03.

  python lanes/P2/tham_do/do_constraint.py      ·      python lanes/P2/tham_do/do_constraint.py selftest"""
from __future__ import annotations

import json
import math
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, ".tmp_v6", "results")
CHI_TIEU = {"req1": (">=", 0.86), "req2": (">=", 0.90), "req3": (">=", 0.97), "req4": ("<=", 0.03), "req5": (">=", 0.92), "req9": ("<=", 0.08)}


def doc(tag: str) -> list[dict]:
    with open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
        return json.load(fh)["rows"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def dat(ten: str, v: float, lo: float, hi: float) -> str:
    """«ĐẠT» chi khi ca khoang 95 % nam phia dung cua chi tieu; «chưa đạt» khi ca khoang nam phia sai; con lai «chưa chắc»."""
    dau, t = CHI_TIEU[ten]
    if any(math.isnan(x) for x in (v, lo, hi)):
        return "—"
    tot = (lambda x: x >= t) if dau == ">=" else (lambda x: x <= t)
    if tot(lo) and tot(hi):
        return "ĐẠT"
    if not tot(lo) and not tot(hi):
        return "chưa đạt"
    return "chưa chắc"


def o_ti_le(ten: str, kn: tuple[int, int]) -> str:
    k, n = kn
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({100 * lo:.1f}–{100 * hi:.1f}) · {dat(ten, k / n, lo, hi)}"


def req5(rows: list[dict]) -> tuple[int, int]:
    app = [r for r in rows if r.get("kind") == "nen_toan_cuc" and r["exp"] == "01" and r.get("k1") != "04"]
    return sum(r["got"] not in ("02", "03") for r in app), len(app)


def bang(ten_bo: dict[str, list[dict]]) -> list[str]:
    from v6.product import e2e_test as E
    L = ["| Tập | Tệp chấm | Req 1 macro-F1 (≥ 0,86) | Req 2 không bỏ sót (≥ 0,90) | Req 3 đáng tin (≥ 0,97) | Req 4 vu oan (≤ 3 %) | Req 5 khử ồn vô hại (≥ 92 %) | Req 9 ra 04 (≤ 8 %) |",
         "|---|---|---|---|---|---|---|---|"]
    for ten, rows in ten_bo.items():
        m = E.contract_metrics(rows)
        lo, hi = m["req1_ci"]
        r1 = f"{m['req1']:.3f} ({lo:.3f}–{hi:.3f}) · {dat('req1', m['req1'], lo, hi)}"
        L.append(f"| {ten} | {m['n_scored']} | {r1} | {o_ti_le('req2', m['req2'])} | {o_ti_le('req3', m['req3'])} | {o_ti_le('req4', m['req4'])} | "
                 f"{o_ti_le('req5', req5(rows))} | {o_ti_le('req9', m['req9'])} |")
    return L


def selftest() -> None:
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.29 and math.isnan(wilson(0, 0)[0])
    assert dat("req4", 0.01, 0.0, 0.02) == "ĐẠT" and dat("req4", 0.1, 0.05, 0.15) == "chưa đạt" and dat("req4", 0.03, 0.01, 0.06) == "chưa chắc"
    assert dat("req2", 0.95, 0.91, 0.98) == "ĐẠT" and dat("req2", 0.5, 0.4, 0.6) == "chưa đạt"
    rows = [{"kind": "nen_toan_cuc", "exp": "01", "got": "01", "k1": "nhan"}, {"kind": "nen_toan_cuc", "exp": "01", "got": "02", "k1": "nhan"},
            {"kind": "nen_toan_cuc", "exp": "02", "got": "02", "k1": "nhan"}]
    assert req5(rows) == (1, 2)
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    cu = doc("_p2_scrape_all_gpu")
    moi = doc("_p2_caovi2_gpu") + doc("_p2_caovisua2_gpu")
    moi_en = doc("_p2_caoen3_gpu") + doc("_p2_caoensua_gpu")          # 14/12: 47 nhom en chua thay (p2x_caoen + p2x_caoensua)
    bo = {"Cào cũ, vi (8 nhóm)": [r for r in cu if r["set"] == "scrapevi"], "Cào cũ, en (20 nhóm)": [r for r in cu if r["set"] == "scrapeen"],
          "Cào cũ, chung": cu, "**Cào mới, vi (37 nhóm chưa thấy)**": moi, "Cào vi, cũ + mới (45 nhóm)": [r for r in cu if r["set"] == "scrapevi"] + moi,
          "**Cào mới, en (47 nhóm chưa thấy)**": moi_en}
    L = ["# Mức đạt chỉ tiêu của hệ thống hiện tại trên ghi âm thật ngoài đời — THĂM DÒ\n",
         "Sinh bởi `lanes/P2/tham_do/do_constraint.py`; hàm chỉ tiêu của `v6.product.e2e_test`. v9F, điểm F, ngưỡng theo độ dài, GPU fp32. "
         "«ĐẠT» chỉ khi cả khoảng 95 % nằm bên đúng của chỉ tiêu. Khoảng: Wilson (tỉ lệ), bootstrap theo người nói (macro-F1). "
         "Tệp cùng kênh không độc lập nên khoảng Wilson hẹp hơn thực tế.\n"] + bang(bo)
    out = os.path.join(BASE, "lanes", "P2", "tham_do", "KET_QUA_CONSTRAINT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
