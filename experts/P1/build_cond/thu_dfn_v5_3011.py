# -*- coding: utf-8 -*-
"""Hàng 13 (NHAT_KY 2.57): D0 = DeepFilterNet3 SNR phần dư THÔ (`snr_dfn_db` < 10 dB → «ồn quá»), không hiệu chỉnh, không chọn ngưỡng.
Chỉ đọc số đo có sẵn (`dieu_kien.jsonl`, đo 24–27/11). Cùng bảng / cổng 2.55 với THU_X4_V5_3011 (v5 đã mở → **lạc quan**).
Tệp thật: p1_tunhien_v1 dev (mọi tệp accept dev, bh = snr_bh_db), chặn oan = D0 chặn VÀ Brouhaha bh ≥ 10 (luật 2.55), tách vi / en.
  .venv/Scripts/python.exe experts/P1/build_cond/thu_dfn_v5_3011.py   → .tmp_v6/results/THU_DFN_V5_3011.md (không ghi đè)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import mo_test_v5 as M5  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl  # noqa: E402
from cham_tram import cases_of  # noqa: E402
from chay_k1 import wilson  # noqa: E402

RES = os.path.join(X.ROOT, ".tmp_v6", "results")
# bản a (THU_DFN_V5_3011.md) dùng nhầm 44 tệp X4 chặn làm «tệp thật dev»; bản b dùng mọi tệp accept dev
# NGUON = gtcrn (NHAT_KY 2.58): số đo do_gtcrn_3011.py, cùng công thức, cùng thước / cổng.
NGUON = sys.argv[1] if len(sys.argv) > 1 else "dfn"
TEN = {"dfn": "DFN3", "gtcrn": "GTCRN"}[NGUON]
OUT = os.path.join(RES, {"dfn": "THU_DFN_V5_3011b.md", "gtcrn": "THU_GTCRN_V5_3011.md"}[NGUON])


def do_snr(bo: str) -> dict:
    if NGUON == "dfn":
        return {r["file"]: r["snr_dfn_db"] for r in jl(os.path.join(V6, bo, "_kiem", "dieu_kien.jsonl"))}
    return {r["file"]: r["snr_gtcrn_db"] for r in jl(os.path.join(RES, f"q3011_gtcrn_{bo}.jsonl"))}


def _w(k: int, n: int) -> str:
    lo, hi = wilson(k, n) if n else (0, 0)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * lo:.1f}–{100 * hi:.1f})"


def main() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    da = M5.dap_an()
    dfn = do_snr(M5.BO)
    e0 = {r["file"]: any("ồn quá" in x for x in r["ly_do"]) for r in jl(os.path.join(M5.K, "cond_nhom_gpu_2611.jsonl"))}
    files = sorted(f for f in da if f in dfn and f in e0)
    assert len(files) == len(da), (len(files), len(da))
    res = {"D0": {f: dfn[f] < 10 for f in files}, "E0": {f: e0[f] for f in files}}
    L = [f"# Hàng 13: D0 = {TEN} SNR phần dư thô < 10 dB trên `{M5.BO}` — **lạc quan** (v5 đã mở; NHAT_KY 2.57 / 2.58)", "",
         f"- {len(files)} tệp. Không hiệu chỉnh, ngưỡng hợp đồng 10 dB. E0 = cond.py (mốc). Cổng 2.55: (a*) ≤ 2 % VÀ bắt rõ ≥ 80 %.", ""]
    Lb, tom = H.bang_snr(res, da, share)
    L += ["## Cả bộ", ""] + Lb + [""]
    L += ["## Theo loại: báo «ồn quá» ở tệp SNR thật ≥ 10 dB (không phải 04) / bắt tệp 04", "", "| loại | D0 | E0 |", "|---|---|---|"]
    for lo in sorted({v["ca"].split(".")[0] for v in da.values()}):
        hl = [f for f in files if da[f]["ca"].split(".")[0] == lo and not da[f]["bien"] and da[f]["snr"] >= 10 and not da[f]["is04"]]
        vp = [f for f in files if da[f]["ca"].split(".")[0] == lo and da[f]["is04"]]
        L.append(f"| {lo} | " + " | ".join(f"{sum(r[f] for f in hl)}/{len(hl)} · {sum(r[f] for f in vp)}/{len(vp)}" for r in res.values()) + " |")
    a, ro = tom["D0"]["a_star"], tom["D0"]["ro"]
    ok = a <= 0.02 and ro[1] and ro[0] / ro[1] >= 0.8
    L += ["", f"- **Cổng 2.55 (v5): (a*) {100 * a:.1f} % · bắt rõ {ro[0]}/{ro[1]} = {100 * ro[0] / max(ro[1], 1):.1f} % → "
          f"{'ĐẠT' if ok else 'KHÔNG ĐẠT'} (lạc quan)**", ""]
    dk = {r["file"]: r for r in jl(os.path.join(V6, "p1_tunhien_v1", "_kiem", "dieu_kien.jsonl"))}
    that = {f: {"bh": dk[f]["snr_bh_db"]} for f in acc if f in dk}
    sn = do_snr("p1_tunhien_v1")
    dt = {f: sn.get(f) for f in that}
    ft = [f for f in that if dt[f] is not None and that[f]["bh"] is not None]
    assert len(that) >= 0.95 * len(acc), (len(that), len(acc))
    L += [f"## Tệp thật `p1_tunhien_v1` dev ({len(ft)} tệp có bh và {TEN}; thiếu {len(that) - len(ft)})", "",
          "| ngôn ngữ | D0 chặn | chặn oan (bh ≥ 10) | bắt tệp bh < 10 |", "|---|---|---|---|"]
    for lg in ("vi", "en"):
        fs = [f for f in ft if f.startswith(lg + "/")]
        ch = [f for f in fs if dt[f] < 10]
        sach, on = [f for f in fs if that[f]["bh"] >= 10], [f for f in fs if that[f]["bh"] < 10]
        L.append(f"| {lg} | {len(ch)}/{len(fs)} | {_w(sum(dt[f] < 10 for f in sach), len(sach))} | {_w(sum(dt[f] < 10 for f in on), len(on))} |")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
