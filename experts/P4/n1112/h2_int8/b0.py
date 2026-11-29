# -*- coding: utf-8 -*-
"""H2 buoc 0 (HUONG_FABLE_1211, CONTEXT #239): int8 "dung cach" cho NHANH RIENG FT-4v (12 tang LoRA da gop). Than XLS-R int8 nhu san pham
(phan chung cua P0, giu nguyen). Chi doi cach luong tu DAU FT-4v:
  fp32   : dau fp32 (moc so sanh — sai so do luong tu dau = 0)
  tensor : quantize_dynamic qint8 theo ca tensor (= san pham hien nay, FTHead int8=True)
  kenh   : quantize_dynamic qint8 THEO KENH dau ra (per_channel_dynamic_qconfig)
  kenh+k : kenh, nhung giu fp32 k tang nhay nhat (do nhay do tren 1/3 so tep, chon roi do tren 2/3 con lai — khong chon tren tap do)
So tren tep fold 0 (natvi + naten, thu tu co dinh): corr khung cot ghep / xoa va max|dp| so voi dau fp32; them so voi OOF fp16 GPU de tham chieu.
Cong buoc 0 (dat truoc): co bien the voi corr trung vi cot ghep >= 0,99, max|dp| p95 <= 0,03 va thoi gian dau <= 1,05 x tensor
(kenh+k: tong thoi gian dau <= tensor + 0,003 RTF 4 nhan quy doi).
  python experts/P4/n1112/h2_int8/b0.py --n 90 --md experts/P4/dem/N1112_H2_B0.md   (CPU 1 luong)"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as Q  # noqa: E402

CACHE = os.path.join(KHO, ".tmp_v6", "cache")


def qhead(Hf, mode: str, giu: tuple = ()):
    """ban sao dau FT-4v fp32 voi cac tang luong tu theo mode; giu = chi so tang de fp32."""
    import torch
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig, quantize_dynamic
    H = copy.deepcopy(Hf)
    if mode == "fp32":
        return H
    qc = per_channel_dynamic_qconfig if mode == "kenh" else default_dynamic_qconfig
    for k in range(len(H.layers)):
        if k not in giu:
            H.layers[k] = quantize_dynamic(H.layers[k], {torch.nn.Linear: qc}, dtype=torch.qint8)
    return H


def chay(mq, H, fx, ys: list) -> tuple:
    t = time.time(); out = [Q.diem(mq, H, fx, y) for y in ys]
    return out, time.time() - t


def so(a: list, b: list) -> dict:
    c0, c1, m0 = [], [], []
    for x, y in zip(a, b):
        T = min(len(x), len(y))
        for j, c in ((0, c0), (1, c1)):
            u, v = x[:T, j].astype(np.float64), y[:T, j].astype(np.float64)
            c.append(np.corrcoef(u, v)[0, 1] if u.std() > 1e-6 and v.std() > 1e-6 else 1.0)
        m0.append(float(np.abs(x[:T, :2] - y[:T, :2]).max()))
    return {"corr0": float(np.median(c0)), "corr1": float(np.median(c1)), "dp95": float(np.percentile(m0, 95)), "dpmax": float(np.max(m0))}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=90); ap.add_argument("--md", default="")
    a = ap.parse_args()
    sys.path.insert(0, Q.HT)
    from v6.product.fthead import FTHead
    ds = Q.ds_tep(0); ds = ds[:: max(1, len(ds) // a.n)][: a.n]
    ys = [Q.doc(w) for _, w in ds]; dur = sum(len(y) for y in ys) / Q.SR
    mq, L12, ln, fx = Q.nap(1)
    Hf = FTHead(os.path.join(CACHE, "ft_ft4v_f0.pt"), L12, ln, int8=False)
    orig = pickle.load(open(os.path.join(CACHE, "boundary_oof_ft4v_f0.pkl"), "rb"))
    oo = [np.asarray(orig[i], np.float32) for i, _ in ds]
    R, P = {}, {}
    for m in ("fp32", "tensor", "kenh"):
        P[m], t = chay(mq, qhead(Hf, m), fx, ys); R[m] = {"t": t}
        print(f"{m}: {t:.0f} s cho {dur:.0f} s am", flush=True)
    # do nhay (1/3 dau): moi lan giu fp32 MOT tang, phan con lai theo kenh
    k3 = len(ys) // 3
    base = so(P["kenh"][:k3], P["fp32"][:k3])["corr0"]
    nhay = []
    for k in range(len(Hf.layers)):
        pk, _ = chay(mq, qhead(Hf, "kenh", (k,)), fx, ys[:k3])
        nhay.append((so(pk, P["fp32"][:k3])["corr0"] - base, k))
        print(f"giu fp32 tang {k}: dcorr0 {nhay[-1][0]:+.4f}", flush=True)
    top = tuple(k for _, k in sorted(nhay, reverse=True)[:2])
    for g in (top[:1], top[:2]):
        nm = "kenh+" + "+".join(map(str, g))
        P[nm], t = chay(mq, qhead(Hf, "kenh", g), fx, ys); R[nm] = {"t": t}
    L = [f"# N1112 H2 bước 0 — int8 cho đầu FT-4v riêng ({len(ys)} tệp fold 0, {dur:.0f} s âm; thân XLS-R int8 như sản phẩm; CPU 1 luồng)", "",
         "So với đầu fp32 (cùng thân int8) trên 2/3 tệp KHÔNG dùng để chọn tầng nhạy; cột «OOF» = so với OOF fp16 GPU (tham chiếu).", "",
         "| biến thể | corr khung ghép (trung vị) | corr xoá | max\\|Δp\\| p95 | max | corr ghép vs OOF | thời gian đầu (s) | × tensor |", "|---|---|---|---|---|---|---|---|"]
    ev = slice(k3, None)
    for m in P:
        s = so(P[m][ev], P["fp32"][ev]); o = so(P[m][ev], oo[ev])
        L.append(f"| {m} | {s['corr0']:.4f} | {s['corr1']:.4f} | {s['dp95']:.4f} | {s['dpmax']:.4f} | {o['corr0']:.4f} | {R[m]['t']:.0f} | {R[m]['t'] / R['tensor']['t']:.2f} |")
        R[m].update(s)
    L += ["", "Độ nhạy (1/3 đầu, giữ fp32 MỘT tầng, Δ corr ghép so với «kenh»): " + ", ".join(f"t{k} {d:+.4f}" for d, k in sorted(nhay, reverse=True)[:5])]
    ok = [m for m in P if m not in ("fp32",) and R[m]["corr0"] >= 0.99 and R[m]["dp95"] <= 0.03 and R[m]["t"] <= 1.05 * R["tensor"]["t"] * (1.0 if "+" not in m else 1.2)]
    L += ["", "**Cổng bước 0** (corr ghép ≥ 0,99, max|Δp| p95 ≤ 0,03, thời gian ≤ 1,05 × tensor; kenh+k nới ×1,2 — sẽ quy RTF thật ở bước 1): "
          + (f"ĐẠT: {', '.join(ok)}" if ok else "BẠI")]
    md = "\n".join(L); print(md)
    if a.md:
        open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(md + "\n")


if __name__ == "__main__":
    main()
