# -*- coding: utf-8 -*-
"""Hàng 14 · 14-A: dùng S7 (hồi quy SNR theo cửa sổ XLS-R + gộp năng lượng, hang13_s7_0712) để ước nền %. Huấn duyệt 11/12;
NHAT_KY_P1 2.164.

LUẬT CHỐT TRƯỚC (viết trước khi có số):
  * Điểm: hang13_s7_0712.diem_s7 nguyên văn (OOF 3 fold theo base trên v4 dev; tệp thật: học cả tập), chỉ lấy cách gộp 'nl';
    nền% ước = 100 / (1 + 10^(SNR_nl / 10)) (đúng Σ nền / Σ tổng của cách gộp 'nl'). Đầu u ∈ {X2 ridge, X1 HGB}.
  * Dữ liệu, ca biên, khả thi, khoá chọn GIỐNG lượt C1–C4 (hang14_0712 / hang14_chon_0712 / hang14_c34_0712, 2.150–2.152):
      v4 dev 574 tệp (nen_* + goc, fold 0–2); chọn trên fold 2; dương p > 11, âm p < 9, biên 9–11 bỏ.
      Tệp thật dev accept (hang14_0712.du_lieu: 657; tệp nào không có vector cửa sổ thì báo và bỏ).
      Khả thi: chặn oan v4 fold 2 ≤ 2 % VÀ chặn oan tệp thật ≤ 2 % mỗi ngôn ngữ (cách đếm nhóm; chưa có phép đo độc lập, 2.150).
      Chặn khi nền% ước > t, t ∈ {5; 6; …; 20}. Chọn: khả thi → bắt fold 2 cao nhất → tổng chặn oan thấp → X2 < X1 → t lớn hơn.
  * Báo kèm: bắt / chặn oan trên cả fold 0–2 (OOF) và bắt theo loại nền ở ứng viên chọn.
  * Không khả thi hoặc bắt < 90 % → dừng, không nới. Khả thi và bắt ≥ 90 % → hỏi Huấn mở p1_nen_v1 (chưa mở) MỘT lần.
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/hang14_s7_1112.py  (→ .tmp_v6/results/hang14_0712/CHON_HANG14_S7.md)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang13_s7_0712 as S7  # noqa: E402  (BLAS 1 luồng qua hang13_0712)
import numpy as np  # noqa: E402

import hang14_0712 as H14  # noqa: E402
import hang14_chon_0712 as HC  # noqa: E402

H13 = S7.H13
OUT = os.path.join(H14.OUT, "CHON_HANG14_S7.md")


def nen_pct(snr: np.ndarray) -> np.ndarray:
    return 100 / (1 + 10 ** (snr / 10))


def rel(p: str, goc: str) -> str:
    return os.path.relpath(p, goc).replace(os.sep, "/")


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    da, Vp, tr, ev, acc, share, bh = H13.tap()
    v4, th = H14.du_lieu()
    k4 = [rel(r["tep"], H14.V4) for r in v4]
    kt = [rel(r["tep"], H14.TH) for r in th]
    iv, it = {f: i for i, f in enumerate(ev)}, {f: i for i, f in enumerate(acc)}
    assert all(f in iv for f in k4), "tệp v4 hàng 14 thiếu trong ev"
    co = [i for i, f in enumerate(kt) if f in it]
    th2 = [th[i] for i in co]
    se = np.array([r["fold"] == 2 for r in v4])
    v4se = [r for r, s in zip(v4, se) if s]
    L = ["# Hàng 14 · 14-A (S7 cửa sổ XLS-R + gộp năng lượng → nền %) · v4 fold 2 + tệp thật dev", "",
         f"- Tệp thật có vector cửa sổ: {len(th2)}/{len(th)} (thiếu: {', '.join(kt[i] for i in range(len(kt)) if kt[i] not in it) or 'không'}).", "",
         "| đầu | t | bắt fold 2 (p > 11) | chặn oan v4 fold 2 (p < 9) | oan thật vi | oan thật en | khả thi | bắt fold 0–2 (OOF) | oan v4 fold 0–2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    best, sc = None, {}
    for o, (u, c, s_ev, s_t) in enumerate(S7.diem_s7(tr, ev, acc, da)):
        if c != "nl":
            continue
        e4 = nen_pct(s_ev[[iv[f] for f in k4]])
        et = nen_pct(s_t[[it[kt[i]] for i in co]])
        sc[u] = (e4, et)
        tot = None
        for t in range(5, 21):
            d = HC.danh_gia(e4[se], et, t, v4se, th2, {})
            kt_ = HC.kha_thi(d)
            k = (kt_, d["bat"][0], -(d["oan_v4"][0] + d["oan_vi"][0] + d["oan_en"][0]), -o, t)
            if tot is None or k > tot[0]:
                tot = (k, t, d)
            if kt_ and (best is None or k > best[0]):
                best = (k, u, t, d)
        _, t, d = tot
        da_ = HC.danh_gia(e4, et, t, v4, th2, {})
        L.append(f"| {u} | {t} | {H14._wilson(*d['bat'])} | {H14._wilson(*d['oan_v4'])} | {H14._wilson(*d['oan_vi'])} | "
                 f"{H14._wilson(*d['oan_en'])} | {'có' if HC.kha_thi(d) else 'không'} | {H14._wilson(*da_['bat'])} | {H14._wilson(*da_['oan_v4'])} |")
    if best is None:
        L += ["", "**Không đầu / ngưỡng nào khả thi → DỪNG theo luật, không nới.**"]
    else:
        _, u, t, d = best
        e4 = sc[u][0]
        CA = {c["file"]: c["ca"].split(".")[0] for c in json.load(open(os.path.join(H14.V4, "cases.json"), encoding="utf-8"))}
        loai = np.array([CA[k] for k in k4])
        L += ["", f"**Chọn: S7 {u}/nl, t = {t} %** · bắt fold 2 {H14._wilson(*d['bat'])} · "
                  f"{'bắt ≥ 90 % → hỏi Huấn mở p1_nen_v1' if d['bat'][0] >= 0.9 * d['bat'][1] else 'bắt < 90 % → DỪNG, không mở p1_nen_v1'}", "",
              "Bắt theo loại nền (p > 11), fold 0–2 OOF: " + " · ".join(
                  f"{lo} {int(((e4 > t) & (np.array([r['p'] for r in v4]) > 11) & (loai == lo)).sum())}/"
                  f"{int(((np.array([r['p'] for r in v4]) > 11) & (loai == lo)).sum())}" for lo in sorted(set(loai)) if lo != "goc")]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
