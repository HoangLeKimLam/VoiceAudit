# -*- coding: utf-8 -*-
"""P4 - E3 buoc 2 (lanes/P4/NGHIEN_CUU_0711.md §5): tach hieu ung MUC TIEU HOC tren bieu dien dong bang — cung hoc_bien_v2 (L12 PCA 64, --aug
--them p4_hoc_khop), CE (v2c) vs CE + loss duoi (v2t, --duoi 0.5). Do TPR o ngan sach 0,5 %/tep (nguong = p99,5 max tep that cung ngon ngu,
fold khac; dong (a) moi tep that, dong (b) khong VSS) tai moc: catlang B (xoa, ghep) va xoa noi khop p4_xoakhop_mophong (+-0,5 s).
QUA khi v2t - v2c >= +5 diem TPR tren catlang B xoa VA xk xoa, dong (b) 7a khong giam qua 0,01 (BIEN_<tag>.md), p99,5 max tep that khong tang.
  python -m experts.P4.e3_buoc2 [--tags v2c v2t]   -> experts/P4/dem/E3_BUOC2.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

from experts.P4 import common as C


def tpr(tag: str, bo: str, cot: int, kinds: tuple, th: dict) -> tuple[int, int]:
    sc = pickle.load(open(os.path.join(C.OOF_DIR, f"bien_{tag}_{bo}.pkl"), "rb"))
    k_, n_ = 0, 0
    for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
        if r["kind"] not in kinds or r["id"] not in sc or r["meta"].get("lockbox"):
            continue
        P = np.asarray(sc[r["id"]], np.float32)
        t0 = th[(r["meta"]["lang"], C.D.person_fold(r["meta"]))][cot]
        for e in r["meta"]["edits"]:
            for t in ([e["joint"]] if "joint" in e else [e["start"], e["end"]]):
                k = int(round(t / C.DT))
                n_ += 1; k_ += bool(P[max(0, k - 25):k + 26, cot].max() > t0)
    return k_, n_


def main() -> None:
    from experts.P4 import do_dieu_kien as DK
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["v2c", "v2t"])
    a = ap.parse_args()
    items = C.items_nat()
    real_a = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    real_b = {i: v for i, v in real_a.items() if str(items[i]["meta"].get("source")) != "vss"}
    L = ["# E3 bước 2 — CE (v2c) vs CE + loss đuôi (v2t) trên L12 đóng băng, cùng dữ liệu (natvi / naten + p4_hoc_khop, --aug)", "",
         "TPR tại mốc ở ngân sách 0,5 %/tệp (ngưỡng p99,5 max tệp thật cùng ngôn ngữ, fold khác). (a) mọi tệp thật; (b) không VSS.", "",
         "| arm | dòng | ngưỡng xoá vi / en (trung bình fold) | catlang B xoá | catlang B ghép | xk xoá |", "|---|---|---|---|---|---|"]
    R = {}
    for tag in a.tags:
        nat = pickle.load(open(os.path.join(C.OOF_DIR, f"bien_{tag}.pkl"), "rb"))
        for dong, real in (("a", real_a), ("b", real_b)):
            th = DK.nguong(nat, real)
            cx = tpr(tag, "p4_catlang_B", 1, ("xoa_loi",), th)
            cg = tpr(tag, "p4_catlang_B", 0, ("ghep_thay", "ghep_chen"), th)
            xk = tpr(tag, "p4_xoakhop_mophong", 1, ("xoa_loi",), th)
            tv = np.mean([th[("vi", f)][1] for f in range(5)]); te = np.mean([th[("en", f)][1] for f in range(5)])
            R[(tag, dong)] = (cx, cg, xk, tv, te)
            f = lambda kn: f"{kn[0]} / {kn[1]} = {kn[0] / max(kn[1], 1):.0%}"
            L.append(f"| {tag} | ({dong}) | {tv:.3f} / {te:.3f} | {f(cx)} | {f(cg)} | {f(xk)} |")
    d = lambda t, j: R[(t, "a")][j][0] / max(R[(t, "a")][j][1], 1)
    cap = [(c, t) for c, t in (("v2c", "v2t"), ("v2c_s1", "v2t_s1"), ("v2c_s2", "v2t_s2")) if (c, "a") in R and (t, "a") in R]
    if cap:
        L += ["", "**Δ TPR (loss đuôi − CE), dòng (a), từng cặp seed:**", "", "| cặp | catlang B xoá | catlang B ghép | xk xoá | ngưỡng xoá vi Δ |", "|---|---|---|---|---|"]
        D = []
        for c, t in cap:
            row = [100 * (d(t, j) - d(c, j)) for j in range(3)] + [R[(t, "a")][3] - R[(c, "a")][3]]
            D.append(row)
            L.append(f"| {t} − {c} | {row[0]:+.1f} | {row[1]:+.1f} | {row[2]:+.1f} | {row[3]:+.3f} |")
        m = np.mean(D, 0)
        L += [f"| **trung bình {len(D)} seed** | **{m[0]:+.1f}** | **{m[1]:+.1f}** | **{m[2]:+.1f}** | {m[3]:+.3f} |", "",
              f"Tiêu chí: catlang B xoá VÀ xk xoá ≥ +5 điểm (trung bình seed) → {'ĐẠT' if m[0] >= 5 and m[2] >= 5 else 'KHÔNG ĐẠT'}; "
              "thêm điều kiện dòng (b) 7a / p99,5 tệp thật: `BIEN_v2c.md` / `BIEN_v2t.md` (seed 0)."]
    p = os.path.join(C.DEM, "E3_BUOC2.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


if __name__ == "__main__":
    main()
