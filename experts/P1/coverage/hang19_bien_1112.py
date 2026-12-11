# -*- coding: utf-8 -*-
"""Hàng 19 · 19-A: chấm lại p1_nguoi_v1 với «ca khó» (tiếng cười / giọng chen như nền) là ca biên — Huấn 07/12, duyệt chạy 11/12;
NHAT_KY_P1 2.164.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Nhãn số người: nghe_0712.nhan19('chat') (nhãn dựng + nguồn có khúc Huấn xác nhận ≥ 2 người nói rõ; − nguồn không người nói).
    Không sửa cases.json; xác nhận đọc từ _kiem/xac_nhan_khuc_19c_0712.jsonl.
  * Ca biên (bỏ khỏi cổng, báo riêng):
      'P1'  (chính) — tệp mà ô hợp đồng theo 'chat' ≠ theo 'rong' (con số phụ thuộc việc có tính giọng chen hay không);
      'P1+' (phụ)   — tệp có ít nhất một khúc đã nghe có giọng chen (co_giong_chen), dù ô có đổi hay không.
    Báo kèm cách nhóm (nhãn dựng, không bỏ tệp nào) và 'chat' không bỏ tệp.
  * Ô hợp đồng: 1 → accept, 2–4 → canh_bao, ≥ 5 → 04; chấm từng tệp bằng nghe_0712.V.cham_bo (giống cham19b).
  * Cổng HĐ: mỗi ô ≥ 90 % VÀ Wilson dưới tổng ≥ 80 %. Bộ đếm: các bộ trong nghe_0712.UV19 có đủ kết quả (như cham19b).
  * Không đổi bộ đếm, không cài gì; qua cổng thì báo Huấn (bộ đã mở → số lạc quan; cần bộ test mới mới tính chính thức).
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/hang19_bien_1112.py  (→ .tmp_v6/results/CHAM19_BIEN_1112.md, không ghi đè)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nghe_0712 as G  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

OUT = os.path.join(G.V.RES, "CHAM19_BIEN_1112.md")


def o(n: int) -> str:
    return "accept" if n <= 1 else "canh_bao" if n <= 4 else "04"


def bien() -> dict:
    """{cách: tập tệp ca biên}."""
    P = {p["id"]: p for p in map(json.loads, open(os.path.join(G.N, "provenance.jsonl"), encoding="utf-8"))}
    W = {(w["src_id"], round(w["src_start_s"], 2), round(w["dur_s"], 2)): w for w in map(json.loads, open(G.XN19C, encoding="utf-8"))}
    ch, ro = G.nhan19("chat"), G.nhan19("rong")
    p1 = {f for f in ch if o(ch[f]) != o(ro[f])}
    p1c = set()
    for i, p in P.items():
        if any((w := W.get((l["src_id"], round(l["src_start_s"], 2), round(l["dur_s"], 2)))) and w["co_giong_chen"] for l in p["tham_so"]["luot"]):
            p1c.add(f"nguoi/{i}.wav")
    return {"nhom": set(), "chat": set(), "P1": p1, "P1+": p1 | p1c}


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    C = json.load(open(os.path.join(G.N, "cases.json"), encoding="utf-8"))
    nhan = {"nhom": G.nhan19("nhom"), "chat": G.nhan19("chat")}
    B = bien()
    L = ["# Hàng 19 · 19-A: ca khó (giọng chen / tiếng cười) là ca biên · p1_nguoi_v1 (đã mở → lạc quan)", "",
         "Ca biên: " + " · ".join(f"{k} {len(v)} tệp" for k, v in B.items()), "",
         "| bộ đếm | cách | nhận (1) | cảnh báo (2–4) | 04 (> 4) | tổng (Wilson 95 %) | qua cổng |", "|---|---|---|---|---|---|---|"]
    for uv in G.UV19:
        R = {r["file"]: r for r in map(json.loads, open(os.path.join(G.V.RES, f"q3011_p1_nguoi_v1_{uv}.jsonl"), encoding="utf-8"))}
        if any(c["file"] not in R for c in C):
            continue
        for cd, bo in B.items():
            lab = nhan["nhom"] if cd == "nhom" else nhan["chat"]
            g = {x: [0, 0] for x in ("accept", "canh_bao", "04")}
            for c in C:
                if c["file"] in bo:
                    continue
                c2 = {**c, "mong_doi": o(lab[c["file"]])}
                k = G.V.cham_bo(c2, R[c["file"]])
                if k is not None:
                    g[c2["mong_doi"]][0] += k
                    g[c2["mong_doi"]][1] += 1
            ka, n = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
            lo, hi = wilson(ka, n)
            qua = all(a >= 0.9 * m for a, m in g.values() if m) and lo >= 0.8
            L.append(f"| {uv} | {cd} | " + " | ".join(f"{a}/{m}" for a, m in g.values())
                     + f" | {ka}/{n} = {100 * ka / n:.1f} % ({100 * lo:.1f}–{100 * hi:.1f}) | {'có' if qua else 'không'} |")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
