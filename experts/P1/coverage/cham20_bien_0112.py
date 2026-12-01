# -*- coding: utf-8 -*-
"""Hàng 20 với ca biên ± 2 điểm (Huấn chốt 01/12; luật NHAT_KY_P1 2.102). Chỉ đọc kết quả có sẵn.

  r = tỉ lệ chồng nhãn (đo trên nguồn). |r − 10| ≤ 2 → ca biên (báo riêng); r > 12 → phải cảnh báo; r < 8 → không được cảnh báo.
  Cổng HĐ: ô 20 % và 40 % mỗi ô ≥ 90 % · Wilson cận dưới dương gộp ≥ 80 % · cảnh báo oan âm gộp ≤ 5 %.

  .venv/Scripts/python.exe experts/P1/coverage/cham20_bien_0112.py      → .tmp_v6/results/CHAM20_BIEN_0112.md
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

ROOT = "D:/VoiceAudit/"
R = ROOT + ".tmp_v6/results/"
V6 = ROOT + "data_labels/v6/"
O_DUONG = ("20pct", "40pct")


def wilson(k: int, n: int) -> tuple:
    if n == 0:
        return 0.0, 0.0, 1.0
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, c - h), min(1.0, c + h)


def pct(k: int, n: int) -> str:
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.1f} % ({100 * lo:.1f}–{100 * hi:.1f})" if n else "0/0"


def cham(rows: list, ten: str) -> list:
    """rows: [{ca, lang, r, cb (bool: có cảnh báo nói chồng)}] → dòng md + kết luận cổng."""
    bien = [x for x in rows if abs(x["r"] - 10) <= 2]
    duong = [x for x in rows if x["r"] > 12]
    am = [x for x in rows if x["r"] < 8]
    L = [f"## {ten}", "", f"- Tệp: {len(rows)} · dương (r > 12) {len(duong)} · âm (r < 8) {len(am)} · ca biên {len(bien)}", "",
         "| ô danh nghĩa | dương: có cảnh báo | âm: cảnh báo oan | biên: có cảnh báo |", "|---|---|---|---|"]
    o = sorted({x["ca"] for x in rows}, key=lambda c: float(c.split(".")[1].split("pct")[0]))
    ok_o = True
    for c in o:
        d = [x for x in duong if x["ca"] == c]
        a = [x for x in am if x["ca"] == c]
        b = [x for x in bien if x["ca"] == c]
        L.append(f"| {c} | {pct(sum(x['cb'] for x in d), len(d))} | {pct(sum(x['cb'] for x in a), len(a))} | {sum(x['cb'] for x in b)}/{len(b)} |")
        if c.split(".")[1].startswith(O_DUONG) and d:
            ok_o &= sum(x["cb"] for x in d) / len(d) >= 0.9
    kd, ka = sum(x["cb"] for x in duong), sum(x["cb"] for x in am)
    lb, oan = wilson(kd, len(duong))[1], ka / max(len(am), 1)
    ok = ok_o and lb >= 0.8 and oan <= 0.05
    L += ["", "| ngôn ngữ | dương bắt | âm cảnh báo oan |", "|---|---|---|"]
    for lg in ("vi", "en"):
        L.append(f"| {lg} | {pct(sum(x['cb'] for x in duong if x['lang'] == lg), sum(x['lang'] == lg for x in duong))} | "
                 f"{pct(sum(x['cb'] for x in am if x['lang'] == lg), sum(x['lang'] == lg for x in am))} |")
    L += ["", f"- **Cổng HĐ:** ô 20 % / 40 % mỗi ô ≥ 90 %: {'đạt' if ok_o else 'TRƯỢT'} · dương gộp {pct(kd, len(duong))}, "
          f"Wilson cận dưới {100 * lb:.1f} % (≥ 80 %) · cảnh báo oan {pct(ka, len(am))} (≤ 5 %) → **{'ĐẠT' if ok else 'TRƯỢT'}**", ""]
    return L, ok, kd + (len(am) - ka)


def dev() -> dict:
    out = {}
    for r in map(json.loads, open(R + "OVFT_DEV_3011.jsonl", encoding="utf-8")):
        out.setdefault(r["mo_hinh"], []).append({"ca": r["ca"], "lang": r["lang"], "r": r["label_pct"], "cb": r["est_pct"] > 10})
    return out


def bo_mo(bo: str, kq: str) -> list:
    """Bộ đã mở: nhãn từ provenance, cảnh báo từ kết quả K1 (k1moi)."""
    lab = {}
    for p in map(json.loads, open(V6 + bo + "/provenance.jsonl", encoding="utf-8")):
        if p["ca"].startswith("noichong.") and (p.get("do_lai") or {}).get("noi_chong_pct_do") is not None:
            lab[p["file"].split(bo + "/", 1)[-1]] = (p["ca"].split("_")[0], p["do_lai"]["noi_chong_pct_do"])
    rows = []
    for r in map(json.loads, open(kq, encoding="utf-8")):
        if r["file"] in lab:
            ca, rr = lab[r["file"]]
            rows.append({"ca": ca, "lang": "vi" if "_vi_" in r["file"] else "en", "r": rr, "cb": "nói chồng" in r["warnings"]})
    return rows


def main() -> None:
    L = ["# Hàng 20: ca biên ± 2 điểm (Huấn chốt 01/12; luật 2.102)", "",
         "- r = tỉ lệ chồng nhãn đo trên nguồn. |r − 10| ≤ 2 → ca biên, báo riêng. r > 12 phải cảnh báo; r < 8 không được cảnh báo.", ""]
    ket = {}
    for m, rows in dev().items():
        x, ok, dung = cham(rows, f"Dev cùng giới (chọn): {m}")
        L += x
        ket[m] = (ok, dung)
    qua = [m for m, (ok, _) in ket.items() if ok]
    chon = None if not qua else max(qua, key=lambda m: (ket[m][1], m == "goc"))
    L += [f"- **Chọn trên dev (2.102):** {'không ứng viên nào qua cổng → KHÔNG mở `p1_noichong_v3`, hàng 20 vẫn trượt' if chon is None else f'chọn `{chon}` → mở `p1_noichong_v3` một lần'}", "",
          "# Báo kèm: bộ đã mở (k1moi, chỉ tham khảo)", ""]
    for bo in ("p1_noichong_v2", "p1_k1bosung_v1"):
        f = sorted(glob.glob(R + f"q*_{bo}_k1moi.jsonl"))
        if f:
            L += cham(bo_mo(bo, f[-1]), f"{bo} · k1moi (`{os.path.basename(f[-1])}`)")[0]
        else:
            L += [f"## {bo}", "", "- chưa có kết quả k1moi", ""]
    open(R + "CHAM20_BIEN_0112.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
