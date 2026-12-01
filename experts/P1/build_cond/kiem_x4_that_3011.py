# -*- coding: utf-8 -*-
"""Kiểm chéo X4 (2.52 B, mốc 0,528) trên tệp thật p1_tunhien_v1 dev (nhận) theo Brouhaha `bh` và `snr_nghi` (PHAN_BIEN_HANG13_CLAUDE_3011, Huấn 30/11).
Chỉ đọc số đo có sẵn; không sửa cond.py. Dựng lại X4 đúng như thu_h1b_snr.bao_kem (khớp cả train, mốc trên OOF v4 dev) và kiểm lại số tệp bị chặn = 44.
Báo: (1) phân bố cả 656 tệp theo bh / snr_nghi / WADA (đối chiếu bảng phản biện); (2) 44 tệp X4 chặn theo dải bh; (3) chặn oan theo phép đo độc lập,
tách vi / en, Wilson 95 %; (4) độ phủ của X4 trên tệp thật ồn (bh và snr_nghi cùng < 10 dB).

  .venv/Scripts/python.exe experts/P1/build_cond/kiem_x4_that_3011.py      → .tmp_v6/results/KIEM_X4_THAT_3011.md + .jsonl (không ghi đè)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
import thu_h1b_snr as B  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, pct  # noqa: E402
from cham_tram import cases_of  # noqa: E402

OUT = os.path.join(X.ROOT, ".tmp_v6", "results", "KIEM_X4_THAT_3011.md")
DAI = (("bh < 5", lambda v: v < 5), ("5 ≤ bh < 10", lambda v: 5 <= v < 10), ("10 ≤ bh < 12", lambda v: 10 <= v < 12),
       ("12 ≤ bh < 15", lambda v: 12 <= v < 15), ("bh ≥ 15", lambda v: v >= 15))


def x4_chan() -> tuple:
    """(tệp 656, tệp bị X4 chặn, mốc) — đúng đường của thu_h1b_snr.run + bao_kem + thu_h1_xlsr.bao_that."""
    da, V, tr, ev = X.du_lieu()
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    e0, e2 = X.e0_of(H.V4), X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0 and f in e2]
    p4 = B.oof_cls(tr, ev, da, V)
    m4 = B.khop_cls([f for f in tr if not da[f]["bien"]], {f: da[f]["snr"] < 10 for f in tr}, V)
    T4 = B.moc(p4, ev, da, share, False)
    VN, AN, e0n = X.vec(NAT), H.dac_trung(NAT), X.e0_of(NAT)
    e2n = X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_that_2611.jsonl"))
    fa = [f for f in acc if f in VN and f in AN and f in e0n and f in e2n]
    s = B.diem_cls(m4, np.stack([VN[f] for f in fa]))
    return fa, {f: float(v) for f, v in zip(fa, s)}, T4, AN, MN


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    fa, s, T4, AN, MN = x4_chan()
    chan = [f for f in fa if s[f] > T4]
    lg = lambda f: f[:2]  # noqa: E731
    bh = {f: MN[f].get("bh") for f in fa}
    sn = {f: MN[f].get("snr_nghi") for f in fa}
    wa = {f: AN[f]["wada_db"] for f in fa}
    L = [f"# Kiểm chéo X4 trên tệp thật p1_tunhien_v1 dev (nhận) — Brouhaha `bh`, `snr_nghi`, WADA (30/11)", "",
         f"- Dựng lại X4 như 2.52 B: mốc t = {T4:.3f}; {len(fa)} tệp; X4 chặn **{len(chan)}** "
         f"({sum(lg(f) == 'vi' for f in chan)} vi / {sum(lg(f) == 'en' for f in chan)} en). Báo cáo 2.52 B: 44 (41 vi / 3 en).",
         f"- Thiếu số đo: bh {sum(bh[f] is None for f in fa)}, snr_nghi {sum(sn[f] is None for f in fa)} tệp (coi như không xác nhận).", "",
         "## 1. Phân bố cả tập (đối chiếu bảng phản biện)", "",
         "| ngôn ngữ | n | bh < 10 | bh < 5 | snr_nghi < 10 | bh VÀ snr_nghi < 10 | 10 ≤ bh < 12 | bh ≥ 15 | WADA < 10 |", "|---|---|---|---|---|---|---|---|---|"]
    lt = lambda d, f, t: d[f] is not None and d[f] < t  # noqa: E731
    for g, fs in (("vi", [f for f in fa if lg(f) == "vi"]), ("en", [f for f in fa if lg(f) == "en"]), ("gộp", fa)):
        L.append(f"| {g} | {len(fs)} | {sum(lt(bh, f, 10) for f in fs)} | {sum(lt(bh, f, 5) for f in fs)} | {sum(lt(sn, f, 10) for f in fs)} | "
                 f"{sum(lt(bh, f, 10) and lt(sn, f, 10) for f in fs)} | {sum(bh[f] is not None and 10 <= bh[f] < 12 for f in fs)} | "
                 f"{sum(bh[f] is not None and bh[f] >= 15 for f in fs)} | {sum(wa[f] < 10 for f in fs)} |")
    L += ["", "## 2. 44 tệp X4 chặn theo dải bh", "", "| dải | vi | en | gộp | trong đó snr_nghi < 10 | trong đó WADA < 10 |", "|---|---|---|---|---|---|"]
    for ten, c in DAI:
        fs = [f for f in chan if bh[f] is not None and c(bh[f])]
        L.append(f"| {ten} | {sum(lg(f) == 'vi' for f in fs)} | {sum(lg(f) == 'en' for f in fs)} | {len(fs)} | {sum(lt(sn, f, 10) for f in fs)} | "
                 f"{sum(wa[f] < 10 for f in fs)} |")
    L += ["", "## 3. Chặn oan theo phép đo độc lập (mẫu số = mọi tệp của ngôn ngữ đó)", "",
          "| định nghĩa «oan» (tệp bị X4 chặn mà …) | vi | en | gộp |", "|---|---|---|---|"]
    dn = (("bh ≥ 10", lambda f: not lt(bh, f, 10)), ("bh ≥ 12", lambda f: not lt(bh, f, 12)),
          ("snr_nghi ≥ 10", lambda f: not lt(sn, f, 10)), ("WADA ≥ 10 (cách P1 cũ)", lambda f: wa[f] >= 10),
          ("bh ≥ 10 VÀ WADA ≥ 10 (đề xuất phản biện)", lambda f: not lt(bh, f, 10) and wa[f] >= 10),
          ("bh ≥ 10 VÀ snr_nghi ≥ 10", lambda f: not lt(bh, f, 10) and not lt(sn, f, 10)),
          ("không phép đo nào < 10 (bh, snr_nghi, WADA)", lambda f: not lt(bh, f, 10) and not lt(sn, f, 10) and wa[f] >= 10))
    for ten, o in dn:
        cells = []
        for g in ("vi", "en", None):
            fs = [f for f in fa if g is None or lg(f) == g]
            cells.append(pct(sum(o(f) for f in chan if f in set(fs)), len(fs)))
        L.append(f"| {ten} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Độ phủ X4 trên tệp thật ồn (tham khảo; tập này lọc «K1 nhận», không phải tập thiết kế)", "",
          "| tệp ồn theo | vi | en | gộp |", "|---|---|---|---|"]
    for ten, o in (("bh < 10", lambda f: lt(bh, f, 10)), ("bh < 5", lambda f: lt(bh, f, 5)),
                   ("bh VÀ snr_nghi < 10", lambda f: lt(bh, f, 10) and lt(sn, f, 10))):
        cells = []
        for g in ("vi", "en", None):
            fs = [f for f in fa if (g is None or lg(f) == g) and o(f)]
            cells.append(pct(sum(f in set(chan) for f in fs), len(fs)))
        L.append(f"| {ten} | " + " | ".join(cells) + " |")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(OUT[:-3] + ".jsonl", "w", encoding="utf-8") as fh:
        for f in sorted(chan, key=lambda f: (bh[f] is None, bh[f] if bh[f] is not None else 0)):
            fh.write(json.dumps({"file": f, "x4_diem": round(s[f], 3), "bh": bh[f], "snr_nghi": sn[f], "wada": round(wa[f], 2)}, ensure_ascii=False) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
