# -*- coding: utf-8 -*-
"""Gói P4 `p4_ghep_xoa_v1` (29/11/2026) — kênh ghép (cột 0) và xoá (cột 1) của lane P4, dạng OOF theo hợp đồng H3 (`lanes/CHUNG.md` §4).

Thành phần (mọi tệp nguồn là OOF 5 fold theo người nói đã có trong `experts/P4/oof/`):
  - cột 0 GHÉP = cột 0 của `fbge3_<nen>.pkl`: nền P0 + TR3 (Zipformer TR, 3 seed) + LoRA w2v-BERT `bg` (vi) / W + `bg` (en), gộp muộn tại đỉnh.
    KHÔNG có MEPD (đầu dò mép kia chưa có trọng số lưu được — xem README §4).
  - cột 1 XOÁ  = cột 1 của `h6w6b2m3_<nen>.pkl`: H6 (a2z, x1x, x1g) + TB logit 3 seed LoRA w2v-BERT đoạn 6 s `_w6b2` (âm khó B2).
  - giải mã: A2X (`experts/P4/n1111/q02_req10_en/wx.py giai_ma`) với bộ chọn mép A1 HỌC LẠI trên chính bound này (A1R,
    `experts/P4/cache/giai_ma_hoc_w6b2m3_nomep_<nen>_ns005.pkl`).
<nen> ∈ {vft4v, vft4vs1, vft4vs2}: 3 nền (3 seed của chồng nền FT-4v). Nộp chính: vft4v; hai nền kia để đo độ ổn định.

  python experts/P4/p4_ghep_xoa_v1/build.py oof   [--nen vft4v vft4vs1 vft4vs2]   -> oof_p4_ghep_xoa_v1[_<nen>].pkl (cạnh tệp này)
  python experts/P4/p4_ghep_xoa_v1/build.py kiem  [--nen ...]                     -> kiểm hợp đồng H3 trên tệp đã dựng
  python experts/P4/p4_ghep_xoa_v1/build.py so    --md M [--B 500]               -> bảng chỉ tiêu P0 (req_check) kèm bootstrap
  python experts/P4/p4_ghep_xoa_v1/build.py a1r                                    -> chép 3 mô hình A1R vào weights/
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OOF = os.path.join(KHO, "experts", "P4", "oof")
NEN = ("vft4v", "vft4vs1", "vft4vs2")
TEN = "p4_ghep_xoa_v1"


def ghep_cot(g: dict, x: dict) -> dict:
    """{id: (T, 2) float16} = [cột 0 của g, cột 1 của x], cắt về độ dài ngắn hơn (hàm thuần)."""
    out = {}
    for i in g:
        if i not in x:
            continue
        a, b = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(a), len(b))
        out[i] = np.c_[a[:m], b[:m]].astype(np.float16)
    return out


def kiem_h3(d: dict, can: set) -> list:
    """Danh sách lỗi hợp đồng H3 (rỗng = đạt): đủ id cần, mảng (T, 2) float16, giá trị trong [0, 1], T > 0 (hàm thuần)."""
    loi = []
    thieu = can - set(d)
    if thieu:
        loi.append(f"thieu {len(thieu)} id, vd {sorted(thieu)[:3]}")
    for i, v in d.items():
        v = np.asarray(v)
        if v.ndim != 2 or v.shape[1] != 2 or v.dtype != np.float16 or len(v) == 0:
            loi.append(f"{i}: dang {v.shape} {v.dtype}"); break
        if not (np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1):
            loi.append(f"{i}: gia tri ngoai [0, 1]"); break
    return loi


def ten_tep(nen: str) -> str:
    return os.path.join(HERE, f"oof_{TEN}.pkl" if nen == "vft4v" else f"oof_{TEN}_{nen}.pkl")


def id_can() -> set:
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    return {i for i, it in C.items_nat().items() if it["set"] in C.NAT and it["cfg"] == "goc"}


def oof(a) -> None:
    for s in a.nen:
        g, x = (pickle.load(open(os.path.join(OOF, f"{n}_{s}.pkl"), "rb")) for n in ("fbge3", "h6w6b2m3"))
        d = ghep_cot(g, x); p = ten_tep(s); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"{s}: {len(d)} id -> {p}", flush=True)


def kiem(a) -> None:
    can = id_can(); ok = True
    for s in a.nen:
        d = pickle.load(open(ten_tep(s), "rb")); loi = kiem_h3(d, can); ok &= not loi
        print(f"{s}: {len(d)} id (can {len(can)} natvi / naten goc): {'DAT' if not loi else loi}", flush=True)
    sys.exit(0 if ok else 1)


def a1r(a) -> None:
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    for s in NEN:
        src = os.path.join(KHO, "experts", "P4", "cache", f"giai_ma_hoc_w6b2m3_nomep_{s}_ns005.pkl")
        dst = os.path.join(HERE, "weights", f"a1r_{s}.pkl"); shutil.copy2(src, dst); print(src, "->", dst)


def so(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); sys.path.insert(0, KHO)
    import on_dinh as OD
    import s5b
    from v6.natural import req_check as RC
    rng = np.random.default_rng(0); K = ("7a", "7b", "10", "11", "10P4", "11P4", "4")
    CT = {"7a": (0.80, 1), "7b": (0.65, 1), "10": (0.78, 1), "11": (0.80, 1), "10P4": (0.78, 1), "11P4": (0.80, 1), "4": (0.03, -1)}
    L = [f"# `{TEN}` — chỉ tiêu P0 theo `v6/natural/req_check` (thước cuối: A2X + A1R, phân vị higher, tách dòng xoá, 0,5 % / kênh)", "",
         f"vi = natvi (b) không VSS, en = naten. TB 3 nền + nền thấp nhất; bootstrap tệp {a.B} lần (tệp thật / sửa lấy riêng, ngưỡng giữ nguyên). "
         "«10P4» = Req 10 chỉ trên thao tác ghép + xoá; «11P4» = Req 11 chỉ trên ghép. Mã: `build.py so`.", ""]
    for lg in ("vi", "en"):
        R = []
        for s in NEN:
            b = f"gt_p4_w6b2m3_nomep_{s}_ns005"; o = OD.ghi_rec(b, OD.za1(b)); R.append([o[0.005][i] for i in o["sets"][lg]])
        real = np.array([r["expected"] == "01" for r in R[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        g = [s5b.chi(r) for r in R]; bs = {k: np.zeros(a.B) for k in K}
        for b in range(a.B):
            j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
            m = [s5b.chi([r[x] for x in j]) for r in R]
            for k in K:
                bs[k][b] = np.mean([q[k] for q in m])
        L += [f"## {lg} — {len(ir)} tệp thật, {len(ie)} tệp sửa", "", "| chỉ tiêu | cần | TB 3 nền | " + " | ".join(NEN) + " | KTC 90 % | P(đạt) |", "|---|---|---|---|---|---|---|---|"]
        for k in K:
            c, sg = CT[k]; x = bs[k]; fm = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
            L.append(f"| {s5b.TEN[k]} | {'≤' if sg < 0 else '≥'} {fm(c)} | **{fm(np.mean([q[k] for q in g]))}** | " + " | ".join(fm(q[k]) for q in g)
                     + f" | [{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] | {np.mean(sg * (x - c) >= 0):.2f} |")
        L.append(""); print(lg, "xong", flush=True)
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["oof", "kiem", "so", "a1r"])
    ap.add_argument("--nen", nargs="+", default=list(NEN)); ap.add_argument("--md", default=os.path.join(HERE, "so_chi_tieu.md")); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(); {"oof": oof, "kiem": kiem, "so": so, "a1r": a1r}[a.cmd](a)
