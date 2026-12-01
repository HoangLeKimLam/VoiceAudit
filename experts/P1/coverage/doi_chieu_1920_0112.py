# -*- coding: utf-8 -*-
"""Đối chiếu gói nghe mù 1920 (Gemini, NGHE SƠ BỘ) với cảnh báo K1 trên tệp thật dev. Luật chốt trước: NHAT_KY_P1 2.99 B.

  .venv/Scripts/python.exe experts/P1/coverage/doi_chieu_1920_0112.py      → .tmp_v6/results/DOI_CHIEU_1920_0112.md
"""
from __future__ import annotations

import json
import math
import os
import sys

R = "D:/VoiceAudit/.tmp_v6/results/"
G = "F:/CODING/Voiceaudit_ai002/gemini/"
NHIEU, CHONG = "nhiều người nói", "nói chồng"
N_CB, N_THAT = 98, 638          # K1 cảnh báo «nhiều người nói» trên tệp thật dev, extended (2.96)


def wilson(k: int, n: int) -> str:
    if n == 0:
        return f"{k}/0"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.0f} % ({100 * max(0, c - h):.0f}–{100 * min(1, c + h):.0f})"


def main() -> None:
    kq = {r["stt"]: r for r in map(json.loads, open(G + "KQ_NGHE1920_3011.jsonl", encoding="utf-8"))}
    khoa = json.load(open(R + "nghe1920_khoa_3011.json", encoding="utf-8"))
    assert len(kq) == len(khoa) == 30 and set(kq) == {k["stt"] for k in khoa}, "khoá và kết quả lệch"
    rows = [{**k, **{f"g_{a}": b for a, b in kq[k["stt"]].items()}} for k in khoa]
    L = ["# Đối chiếu gói nghe 1920 (Gemini, **nghe sơ bộ**, chưa phải nhãn) với cảnh báo K1, tệp thật dev (luật 2.99 B)", ""]

    def lat(ds, ten, dk):
        a = [r for r in ds if dk(r)]
        return f"{ten}: {len(a)}"

    # Hàng 19
    cb = [r for r in rows if r["nhom"] == "nhieu_nguoi"]
    kcb = [r for r in rows if r["nhom"] == "khong_canh_bao"]
    cnc = [r for r in rows if r["nhom"] == "chi_noi_chong"]
    mot = lambda r: r["g_so_nguoi"] == 1  # noqa: E731
    k = sum(map(mot, cb))
    L += ["## Hàng 19: «nhiều người nói»", "",
          f"- K1 cảnh báo, Gemini nghe **1 người** (ước cảnh báo oan): **{wilson(k, len(cb))}**",
          f"  - riêng `tu_tin` = cao: {wilson(sum(mot(r) for r in cb if r['g_tu_tin'] == 'cao'), sum(r['g_tu_tin'] == 'cao' for r in cb))}",
          f"  - riêng `co_giong_nen` = true: {wilson(sum(mot(r) for r in cb if r['g_co_giong_nen']), sum(bool(r['g_co_giong_nen']) for r in cb))}",
          f"- Ước tỉ lệ cảnh báo oan trên tệp thật dev: {N_CB}/{N_THAT} × {k}/{len(cb)} = **{100 * N_CB / N_THAT * k / max(len(cb), 1):.1f} %** "
          f"(dùng Wilson của {k}/{len(cb)}: {100 * N_CB / N_THAT:.1f} % × khoảng trên). Gemini hay đếm thừa (2.75) nên đây là cận dưới.",
          f"- K1 không cảnh báo, Gemini nghe ≥ 2 người (sót): {wilson(sum(not mot(r) for r in kcb), len(kcb))}",
          f"  - thêm nhóm «chỉ nói chồng» (K1 không cảnh báo nhiều người): Gemini ≥ 2 người {sum(not mot(r) for r in cnc)}/{len(cnc)}", ""]
    # Hàng 20
    cb20 = [r for r in rows if CHONG in r["canh_bao_k1"]]
    kcb20 = [r for r in rows if CHONG not in r["canh_bao_k1"]]
    L += ["## Hàng 20: «nói chồng» (≥ 10 % thời lượng lời)", "",
          f"- K1 cảnh báo, Gemini ghi `0` hoặc `<5` (cảnh báo oan sơ bộ): **{wilson(sum(r['g_noi_chong'] in ('0', '<5') for r in cb20), len(cb20))}**",
          f"  - ca biên `5-10`: {sum(r['g_noi_chong'] == '5-10' for r in cb20)}/{len(cb20)}; `>10`: {sum(r['g_noi_chong'] == '>10' for r in cb20)}/{len(cb20)}",
          f"- K1 không cảnh báo, Gemini ghi `>10` (sót): {wilson(sum(r['g_noi_chong'] == '>10' for r in kcb20), len(kcb20))}", "",
          "## Từng tệp", "", "| stt | tệp gốc | nhóm | cảnh báo K1 | Gemini: người · chồng · giọng nền · tin | ghi thêm |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["nhom"], r["stt"])):
        w = ", ".join(x for x in r["canh_bao_k1"] if x in (NHIEU, CHONG)) or "–"
        L.append(f"| {r['stt']} | `{r['goc']}` | {r['nhom']} | {w} | {r['g_so_nguoi']} · {r['g_noi_chong']} · "
                 f"{'có' if r['g_co_giong_nen'] else 'không'} · {r['g_tu_tin']} | {str(r.get('g_ghi_them', ''))[:90]} |")
    open(R + "DOI_CHIEU_1920_0112.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
