# -*- coding: utf-8 -*-
"""Tóm một lượt quét T1.x P1 của uv_3011 theo luật chọn NHAT_KY 2.54 (luật 1–3). Chỉ đọc kết quả.
  python experts/P1/coverage/tom_quet_3011.py <tiền tố ca của hàng> <uv1,uv2,...>     (uv đầu = mốc k1moi)
  ví dụ: tom_quet_3011.py tinhieu.matTH k1moi,M12b_z_15_10,...
Cổng: mọi ca của hàng đúng ở cả vi lẫn en (đúng hết các tệp) VÀ không hàng nào khác tụt so với mốc (số tệp đúng theo hàng).
Chọn: qua cổng → tổng đúng cao nhất (hoà: thứ tự đơn giản = thứ tự trong danh sách). Không cấu hình nào qua → báo cấu hình đúng nhiều nhất
trên các ca của hàng mà không tụt hàng khác, ghi KHÔNG ĐẠT.
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import theo_hang as TH  # noqa: E402
from cham_chung import RES  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402


def doc(uv: str) -> dict:
    return {r["file"]: r for r in json.load(open(os.path.join(RES, f"k1_axes_q3011p1set_{uv}.json"), encoding="utf-8"))}


def hang(ca: str) -> str:
    try:
        return TH.hang_cua(ca)
    except KeyError:
        return "khác: " + ca.split(".")[0]


def main(pre: str, uvs: list) -> str:
    R = {u: doc(u) for u in uvs}
    goc = R[uvs[0]]
    assert all(set(r) == set(goc) for r in R.values()), "các cấu hình chấm khác tập tệp"
    hang_dich = hang(next(r["ca"] for r in goc.values() if r["ca"].startswith(pre)))
    theo_h = {u: collections.Counter(hang(r["ca"]) for r in R[u].values() if r["ok"]) for u in uvs}
    ca_h = sorted({r["ca"] for r in goc.values() if hang(r["ca"]) == hang_dich})
    L = [f"# Lượt quét T1.x P1 · hàng «{hang_dich}» · mốc {uvs[0]} (luật NHAT_KY 2.54)", "",
         "| cấu hình | " + " | ".join(ca_h) + " | ca của hàng đúng hết vi+en | hàng khác tụt | tổng đúng | cổng |", "|---|" + "---|" * (len(ca_h) + 4)]
    kq = {}
    for u in uvs:
        cells, het = [], 0
        for ca in ca_h:
            fs = [r for r in R[u].values() if r["ca"] == ca]
            k, n = sum(r["ok"] for r in fs), len(fs)
            cells.append(f"{k}/{n}")
            het += all(all(r["ok"] for r in fs if r["lang"] == lg) for lg in ("vi", "en"))
        tut = {h: (theo_h[uvs[0]][h], theo_h[u][h]) for h in theo_h[uvs[0]] if h != hang_dich and theo_h[u][h] < theo_h[uvs[0]][h]}
        tong = sum(r["ok"] for r in R[u].values())
        dat = het == len(ca_h) and not tut
        kq[u] = (dat, het, tut, tong)
        L.append(f"| {u} | " + " | ".join(cells) + f" | {het}/{len(ca_h)} | {', '.join(f'{h} {a}→{b}' for h, (a, b) in tut.items()) or '—'} | "
                 f"{tong}/{len(goc)} | {'ĐẠT' if dat else '–'} |")
    ung = [u for u in uvs[1:]]
    qua = [u for u in ung if kq[u][0]]
    if qua:
        best = max(qua, key=lambda u: (kq[u][3], -ung.index(u)))
        L += ["", f"**Chọn: {best} — ĐẠT cổng** (tổng đúng {kq[best][3]}/{len(goc)}; mốc {kq[uvs[0]][3]})."]
    else:
        sach = [u for u in ung if not kq[u][2]] or ung
        dich = {u: sum(r["ok"] for r in R[u].values() if hang(r["ca"]) == hang_dich) for u in sach}
        best = max(sach, key=lambda u: (dich[u], kq[u][3], -ung.index(u)))
        n_d = sum(1 for r in goc.values() if hang(r["ca"]) == hang_dich)
        L += ["", f"**Không cấu hình nào qua cổng → KHÔNG ĐẠT.** Tốt nhất trên các ca của hàng mà không tụt hàng khác: {best} "
              f"({dich[best]}/{n_d} = {100 * dich[best] / n_d:.1f} %, Wilson {tuple(round(100 * x, 1) for x in wilson(dich[best], n_d))}); "
              f"mốc {sum(r['ok'] for r in goc.values() if hang(r['ca']) == hang_dich)}/{n_d}."]
    doi = [f for f in goc if goc[f]["ok"] and not R[best][f]["ok"]]
    L += ["", f"Tệp đúng → sai của {best} so với mốc ({len(doi)}): " + ", ".join(sorted(doi)[:40])]
    out = os.path.join(RES, f"TOM_Q3011_{pre.replace('.', '_')}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(main(sys.argv[1], sys.argv[2].split(",")))
