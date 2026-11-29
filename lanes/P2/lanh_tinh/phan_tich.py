# -*- coding: utf-8 -*-
"""P2 — PHAN TICH GHEP CAP bo lanh tinh (p2xlanhvi / p2xlanhen) tu ket qua e2e (.tmp_v6/results/e2e_v9F<tag>.json).
Moi dieu kien so voi ban `goc` cua CUNG tep goc: ti le vu oan (nhan 02 / 03 tren tep duoc cham), so cap doi nhan 01 -> vu oan
va vu oan -> 01, kiem dinh McNemar chinh xac hai phia; kem ti le ra 04 va nhan gan.

  python lanes/P2/lanh_tinh/phan_tich.py [--tag _p2_lanh] [--out lanes/P2/lanh_tinh/KET_QUA.md]
  python lanes/P2/lanh_tinh/phan_tich.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from math import comb

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, ".tmp_v6", "results")
SETS = ("p2xlanhvi", "p2xlanhen")
C04 = ("04", "tu_choi")          # Constraint 04 / tu choi cua K1: khong cham
FA = ("02", "03")
MUC_TIEU = 0.08                  # moi co che lanh tinh <= 8 %


def mcnemar(b: int, c: int) -> float:
    """p hai phia, nhi thuc chinh xac tren cac cap lech (b: goc 01 -> dieu kien vu oan; c: nguoc lai)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def tai(tag: str) -> tuple[list[dict], dict[str, dict]]:
    """(dong e2e, {id: meta manifest})."""
    rows = json.load(open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]
    meta = {}
    for s in SETS:
        p = os.path.join(BASE, "data_labels", "v6", s, "manifest.json")
        if os.path.exists(p):
            meta.update({e["id"]: e["meta"] for e in json.load(open(p, encoding="utf-8"))})
    return [r for r in rows if r["id"] in meta], meta


def bang(rows: list[dict], meta: dict[str, dict]) -> list[dict]:
    """Mot dong moi dieu kien: n cham, vu oan, cap lech so voi goc, p McNemar, 04, nhan gan."""
    scored = {r["id"]: r for r in rows if r.get("k1") not in C04}
    by_cond = defaultdict(dict)                                   # cond -> {base: dong}
    for r in rows:
        m = meta[r["id"]]
        by_cond[m["cond"]][m["base"]] = r
    goc = by_cond.get("goc", {})
    out = []
    for cond, d in by_cond.items():
        sc = [r for r in d.values() if r["id"] in scored]
        k = sum(r["got"] in FA for r in sc)
        b = c = n_pair = 0
        for base, r in d.items():
            g = goc.get(base)
            if g is None or r["id"] not in scored or g["id"] not in scored:
                continue
            n_pair += 1
            b += g["got"] not in FA and r["got"] in FA
            c += g["got"] in FA and r["got"] not in FA
        any_m = meta[next(iter(d.values()))["id"]]["kenh_meta"]
        out.append({"cond": cond, "hang": any_m["hang"], "mo_ta": any_m["mo_ta"], "duoi24": any_m["duoi_24kbps"], "n": len(d), "n_cham": len(sc),
                    "fa": k, "ci": wilson(k, len(sc)), "n_cap": n_pair, "b": b, "c": c, "p": mcnemar(b, c),
                    "n04": sum(r["got"] == "04" for r in sc), "nhan": dict(Counter(r["got"] for r in sc if r["got"] in FA))})
    return sorted(out, key=lambda x: (x["hang"] != "goc", x["hang"], x["cond"]))


def viet(ten: str, t: list[dict]) -> list[str]:
    L = [f"### {ten}", "", "| Hàng | Điều kiện | Mô tả | Chấm | Vu oan | Khoảng 95 % | 01→vu oan / vu oan→01 so với gốc | p McNemar | Ra 04 | Nhãn gán | ≤ 8 % |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in t:
        if not x["n_cham"]:                                           # K1 chuyen 04 het (vd bang hep 8 kHz): khong co gi de cham
            L.append(f"| {x['hang']} | `{x['cond']}`{' *' if x['duoi24'] else ''} | {x['mo_ta']} | 0/{x['n']} | — | — | — | — | — | K1 chuyển 04 cả {x['n']} tệp | không chấm |")
            continue
        r = x["fa"] / x["n_cham"]
        cap = "—" if x["cond"] == "goc" else f"{x['b']} / {x['c']} ({x['n_cap']} cặp)"
        p = "—" if x["cond"] == "goc" else f"{x['p']:.3f}"
        dat = "—" if x["cond"] == "goc" else ("đạt" if r <= MUC_TIEU else "**vượt**")
        L.append(f"| {x['hang']} | `{x['cond']}`{' *' if x['duoi24'] else ''} | {x['mo_ta']} | {x['n_cham']}/{x['n']} | {x['fa']} = {r:.1%} | "
                 f"{x['ci'][0]:.1%}–{x['ci'][1]:.1%} | {cap} | {p} | {x['n04']} | {x['nhan'] or ''} | {dat} |")
    return L + ["", "\\* dưới 24 kbps: báo riêng, không tính chỉ tiêu.", ""]


def selftest() -> None:
    assert mcnemar(0, 0) == 1.0 and abs(mcnemar(5, 0) - 2 / 32) < 1e-12 and mcnemar(3, 3) == 1.0
    lo, hi = wilson(0, 30)
    assert lo == 0.0 and 0.10 < hi < 0.13
    km = {"hang": "h", "mo_ta": "m", "duoi_24kbps": False}
    meta, rows = {}, []
    for i, (g, x) in enumerate((("01", "02"), ("01", "01"), ("02", "01"), ("01", "03"), ("01", "02"))):
        for cond, got in (("goc", g), ("x", x)):
            rid = f"{cond}{i}"
            meta[rid] = {"cond": cond, "base": f"b{i}", "kenh_meta": {**km, "hang": "goc" if cond == "goc" else "h"}}
            rows.append({"id": rid, "got": got, "k1": "04" if (cond == "x" and i == 4) else "nhan"})
    t = {r["cond"]: r for r in bang(rows, meta)}
    assert t["goc"]["fa"] == 1 and t["x"]["n_cham"] == 4 and t["x"]["fa"] == 2 and (t["x"]["b"], t["x"]["c"], t["x"]["n_cap"]) == (2, 1, 4)
    assert bang(rows, meta)[0]["cond"] == "goc" and len(viet("t", bang(rows, meta))) > 5
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag", default="_p2_lanh")
    ap.add_argument("--out", default=os.path.join("lanes", "P2", "lanh_tinh", "KET_QUA.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    rows, meta = tai(a.tag)
    L = [f"# P2 — Vu oan theo cơ chế lành tính (ghép cặp) · e2e `e2e_v9F{a.tag}`", "",
         f"Điểm vận hành F có ngưỡng theo độ dài, định tuyến fold. {len(rows)} tệp đã chạy / {len(meta)} trong manifest. "
         "«Vu oan» = tệp nhãn 01 bị gán 02 hoặc 03, trên các tệp được chấm (không tính tệp K1 chuyển 04 / từ chối). "
         "Mỗi điều kiện so với bản `goc` của cùng tệp gốc. Nguồn: bản cào («01 có khả năng»); biến đổi giả lập bằng ffmpeg / numpy.", ""]
    thiet_bi = json.load(open(os.path.join(RES, f"e2e_v9F{a.tag}.json"), encoding="utf-8")).get("meta", {}).get("thiet_bi")
    if thiet_bi:
        L += [f"**Thiết bị chấm: {thiet_bi}.** Số tuyệt đối không so thẳng được với các báo cáo chạy int8 trên CPU; so sánh từng cặp trong bảng thì cùng một cấu hình.", ""]
    L += ["Cột p là McNemar chính xác hai phía, **chưa hiệu chỉnh cho 30 phép so**: chỉ p < 0,002 mới còn ý nghĩa sau hiệu chỉnh Bonferroni.", ""]
    for ten, pred in (("Tiếng Việt", lambda r: r["set"] == "p2xlanhvi"), ("Tiếng Anh", lambda r: r["set"] == "p2xlanhen"), ("Gộp hai ngôn ngữ", lambda r: True)):
        sub = [r for r in rows if pred(r)]
        if sub:
            L += viet(ten, bang(sub, meta))
    open(os.path.join(BASE, a.out), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
