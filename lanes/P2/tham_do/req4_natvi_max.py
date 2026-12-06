# -*- coding: utf-8 -*-
"""THAM DO (P2, 06/12): Req 4 tren OOF natvi / naten, nguong tu nhien so voi nguong 'max' (lanes/P2/nguong_gop/mo_phong.py),
tach theo nguon (VSS / khac), 01 goc / vua chuyen, va kenh gay vu oan. Khoang 95 %: bootstrap theo nguoi noi (req_check.evaluate).
Nhan da sua theo cau 7 (manifest hien tai), luat diem, khong vung xam - cung thuoc voi ghep_thu. GPU fp32 (diem OOF san co).
Nguong 'max' dung ghi am cao (tap kiem thu cua ca nhom) -> so tham do, KHONG phai so nop.
Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/req4_natvi_max.py"""
from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from typing import Callable

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))

import mo_phong as MP  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

N_BOOT = 1000
SEED = 0
ED = ("02", "03")
KIEU = ("tn", "max")
BO = ("v6natvi", "v6naten")
TEN_KIEU = {"tn": "tự nhiên", "max": "**max**"}
OUT_MD = os.path.join(HERE, "KET_QUA_NATVI_MAX.md")


def la_vss(r: dict) -> bool:
    return str(r["_m"].get("source")) == "vss"


def la_chuyen(r: dict) -> bool:
    return bool(r["_m"].get("edits_khong_tinh"))


def kenh_cua(r: dict) -> set[str]:
    return {x["level2"] + (" (cả tệp)" if x.get("kind") == "global" else "") for x in r["rows"]}


def danh_gia(rs: list[dict]) -> dict:
    e = RC.evaluate(rs, clusters=[RC.person_of(r) for r in rs], n_boot=N_BOOT, seed=SEED)
    return {k: (float(e["v"][k]), int(e["n"][k]), tuple(map(float, e["ci"][k]))) for k in ("2", "4")}


def dem(rs: list[dict], dk: Callable[[dict], bool]) -> tuple[int, int]:
    s = [r for r in rs if dk(r) and r["final"] != "04"]
    return sum(r["final"] in ED for r in s), len(s)


def do_mot(rs: list[dict]) -> dict:
    that = [r for r in rs if r["expected"] == "01"]
    vo = [r for r in that if r["final"] in ED]
    return {"ca_bo": danh_gia(rs), "bo_vss": danh_gia([r for r in rs if not la_vss(r)]),
            "vss": dem(that, la_vss), "khac": dem(that, lambda r: not la_vss(r)),
            "goc": dem(that, lambda r: not la_chuyen(r)), "chuyen": dem(that, la_chuyen),
            "kenh": Counter(k for r in vo for k in kenh_cua(r)),
            "kenh_vss": Counter(k for r in vo if la_vss(r) for k in kenh_cua(r)),
            "nguoi_vss": Counter(RC.person_of(r) for r in vo if la_vss(r)), "n_vo": len(vo)}


def phay(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def pt(x: tuple) -> str:
    v, n, (lo, hi) = x
    return f"{phay(100 * v)} % ({phay(100 * lo)}–{phay(100 * hi)})"


def ty(k: int, n: int) -> str:
    return f"{k} / {n} = {phay(100 * k / n)} %" if n else "—"


def chuoi_dem(d: Counter) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.most_common())


def lap_bang(KQ: dict, n_min: dict, n_lui: int) -> list[str]:
    L = ["# P2 · Req 4 trên natvi / naten với ngưỡng «max», tách theo nguồn (thăm dò, 06/12)", "",
         "Sinh bởi `lanes/P2/tham_do/req4_natvi_max.py`. OOF natvi / naten, nhãn đã sửa theo câu 7, luật điểm (không vùng xám), cùng thước với "
         "`ghep_thu`; điểm GPU fp32. Ngưỡng *max* = lớn hơn giữa ngưỡng tự nhiên và ngưỡng chỉ trên tệp thật ngoài đời (`lanes/P2/nguong_gop/mo_phong.py`). "
         f"Khoảng 95 %: bootstrap theo người nói (`req_check.person_of`, {N_BOOT} lượt, hạt giống {SEED}). "
         "Ngưỡng *max* dùng ghi âm cào (tập kiểm thử chung) nên đây là số thăm dò, không phải số nộp.", "",
         "**Đọc cột VSS:** mọi tệp thật VSS bị vu oan đều thuộc một người nói (mục 2), nên tỉ lệ VSS thực chất là số của một người nói, "
         "và khoảng tin cậy của cả bộ natvi rộng vì khối này lên xuống cùng nhau.", "",
         f"Ngưỡng *max* lùi về ngưỡng tự nhiên khi một (ngôn ngữ, fold) có < {MP.N_MIN_NGOAI} tệp ngoài đời ở các fold khác. "
         f"Số tệp ngoài đời nhỏ nhất dùng cho một (ngôn ngữ, fold): {n_min}; số cặp bị lùi: {n_lui}.", "",
         "Baseline 7,0 % trong tài liệu (`ghep_thu --name ngansach3`) tính trên nhãn **cũ**; trên nhãn đã sửa, ngưỡng tự nhiên ở ns3 cho 4,9 %.", "",
         "## 1. Req 4 và Req 2", "",
         "| Bộ | Ngân sách | Ngưỡng | Req 4 cả bộ | Req 4 bỏ VSS | Vu oan tệp VSS | Vu oan nguồn khác | 01 gốc | vừa chuyển 01 | Req 2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for bo in BO:
        for ns in MP.NGAN_SACH:
            for kieu in KIEU:
                c = KQ[(ns, kieu, bo)]
                L.append(f"| {bo} | {ns} | {TEN_KIEU[kieu]} | {pt(c['ca_bo']['4'])} | {pt(c['bo_vss']['4'])} | {ty(*c['vss'])} | {ty(*c['khac'])} "
                         f"| {ty(*c['goc'])} | {ty(*c['chuyen'])} | {phay(100 * c['ca_bo']['2'][0])} % |")
    L += ["", "## 2. natvi: kênh có dòng trên tệp vu oan (một tệp có thể có nhiều kênh)", "",
          "| Ngân sách | Ngưỡng | Tệp vu oan | Theo kênh (mọi tệp) | Theo kênh (chỉ tệp VSS) | Tệp VSS vu oan theo người nói |", "|---|---|---|---|---|---|"]
    for ns in MP.NGAN_SACH:
        for kieu in KIEU:
            c = KQ[(ns, kieu, "v6natvi")]
            L.append(f"| {ns} | {TEN_KIEU[kieu]} | {c['n_vo']} | {chuoi_dem(c['kenh'])} | {chuoi_dem(c['kenh_vss'])} | {chuoi_dem(c['nguoi_vss'])} |")
    return L


def dem_lui(ngoai: dict) -> tuple[dict, int]:
    """Theo kenh: so tep ngoai doi nho nhat dung cho mot (ngon ngu, fold dich), va tong so cap (kenh, ngon ngu, fold) phai lui ve nguong tu nhien."""
    n_min, n_lui = {}, 0
    for kenh, ds in ngoai.items():
        for lg in sorted({l_ for l_, _, _ in ds}):
            ns = [sum(1 for l_, f_, _ in ds if l_ == lg and f_ != f) for f in range(5)]
            n_min[f"{kenh}/{lg}"] = min(ns)
            n_lui += sum(n < MP.N_MIN_NGOAI for n in ns)
    return n_min, n_lui


def main() -> None:
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    teps, _ = MP.nap_cao()
    ngoai = MP.quan_the_cao(teps, lencal)
    ctx = MP.tao_ctx()
    KQ = {}
    for ten_ns, ns in MP.NGAN_SACH.items():
        for kieu in KIEU:
            ctx.dat_ngoai(None if kieu == "tn" else ngoai, kieu)
            recs = ctx.records(ns["f03"], ns["freg"], ns["fh"], 0.0)
            for bo in BO:
                KQ[(ten_ns, kieu, bo)] = do_mot([r for r in recs if r["set"] == bo])
            print(ten_ns, kieu, "xong", flush=True)
    n_min, n_lui = dem_lui(ngoai)
    L = lap_bang(KQ, n_min, n_lui)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("->", OUT_MD)


if __name__ == "__main__":
    main()
