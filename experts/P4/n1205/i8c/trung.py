# -*- coding: utf-8 -*-
"""05/12 i8c — sang loc KHONG NHAN cho dau GHEP FT-4v int8 (sau #481: int8 theo tensor lech fp32 hiem nhung toi 0,80).
So xac suat khung (softmax, cot 1.. = cot ghep/xoa cua dau) cua cac bien the luong tu hoa voi fp32 TREN CUNG hs[0]; khong dung nhan.
Bien the (DAT TRUOC; ban 23:10 thay ban 23:00 sau thu khoi 2 tep: theo kenh khong hon theo tensor => loi nam o luong tu hoa KICH HOAT, quet theo loai Linear):
  q       theo tensor moi Linear (nhu san pham / I8G, FTHead int8=True)
  c       theo KENH moi Linear (tham khao)
  q_attn  theo tensor, giu fp32 q/k/v/out_proj
  q_fc1   theo tensor, giu fp32 intermediate_dense
  q_fc2   theo tensor, giu fp32 output_dense
  q_l2    theo tensor, giu fp32 2 tang cuoi (10, 11)
Tieu chi (DAT TRUOC 23:10, khong nhan): S(v) = TB p99,9 |dp| cot 1 (ghep) qua 3 seed x 2 ngon ngu. Bien the QUA neu S(v) <= 0,5 S(q) va RTF dau <= 0,30
(fp32 0,44, q 0,18). Chon bien the qua co S nho nhat -> chuoi I8C day du + cong #468 (G1-G3) giu nguyen.
  python experts/P4/n1205/i8c/trung.py [--nvi 60 --nen 30] -> experts/P4/cache/n1205_i8c/trung.json + experts/P4/dem/N1205_I8C_TRUNG.md"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as Q  # noqa: E402

OUT = os.path.join(KHO, "experts", "P4", "cache", "n1205_i8c", "trung.json")
MD = os.path.join(KHO, "experts", "P4", "dem", "N1205_I8C_TRUNG.md")
SEEDS = ("ft4v", "ft4vs1", "ft4vs2")
BT = {"c": ("kenh", set(), ()), "q_attn": ("tensor", set(), ("attention.",)), "q_fc1": ("tensor", set(), ("intermediate_dense",)),
      "q_fc2": ("tensor", set(), ("output_dense",)), "q_l2": ("tensor", {10, 11}, ())}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--nvi", type=int, default=60); ap.add_argument("--nen", type=int, default=30); a = ap.parse_args()
    import torch
    from torch import nn
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig
    torch.set_num_threads(1); sys.path.insert(0, Q.HT)
    from v6.product.fthead import FTHead
    mq, L12, ln, fx = Q.nap(1)
    ds0 = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1112_h1", "ds.pkl"), "rb"))
    ds = [x for x in ds0 if x[2]["lang"] == "vi"][: a.nvi] + [x for x in ds0 if x[2]["lang"] == "en"][: a.nen]
    heads = {}
    for s in SEEDS:
        ck = os.path.join(Q.CACHE, f"ft_{s}_f0.pt")
        Hh = FTHead(ck, L12, ln, int8=False)
        hs = {"h": Hh, "q": FTHead(ck, L12, ln, int8=True)}
        for v, (kieu, giu, bo) in BT.items():
            qc = per_channel_dynamic_qconfig if kieu == "kenh" else default_dynamic_qconfig
            H = copy.copy(Hh)
            H.layers = nn.ModuleList([l if k in giu else torch.quantization.quantize_dynamic(copy.deepcopy(l), {
                ten: qc for ten, x in l.named_modules() if isinstance(x, nn.Linear) and not any(b in ten for b in bo)}) for k, l in enumerate(Hh.layers)])
            hs[v] = H
        heads[s] = hs
    V = ["h", "q", *BT]
    t = {v: 0.0 for v in V}
    d = {s: {v: {"vi": [], "en": []} for v in V[1:]} for s in SEEDS}
    giay = 0.0
    for i, wav, meta, _ in ds:
        y = Q.doc(wav); giay += len(y) / Q.SR
        n, L, ov = len(y), int(Q.CHUNK_S * Q.SR), int(Q.OVL_S * Q.SR)
        for s0 in (list(range(0, max(1, n - ov), L - ov)) or [0]):
            seg = y[s0:s0 + L]
            if len(seg) < Q.SR // 2:
                break
            with torch.no_grad():
                h0 = mq(fx(seg.astype(np.float32), sampling_rate=Q.SR, return_tensors="pt").input_values, output_hidden_states=True).hidden_states[0]
                for s in SEEDS:
                    p = {}
                    for v in V:
                        t0 = time.process_time(); p[v] = heads[s][v].chunk_probs(h0); t[v] += time.process_time() - t0
                    for v in V[1:]:
                        d[s][v][meta["lang"]].append(np.abs(p[v][:, 1:] - p["h"][:, 1:]).astype(np.float32))
    r = {"n": len(ds), "giay": giay, "t": t, "rtf": {v: t[v] / giay / len(SEEDS) for v in V}, "bien": {}}
    for v in V[1:]:
        for lg in ("vi", "en"):
            for c in range(d[SEEDS[0]][v][lg][0].shape[1]):
                for s in SEEDS:
                    x = np.concatenate([z[:, c] for z in d[s][v][lg]])
                    r["bien"][f"{v}|{lg}|c{c + 1}|{s}"] = {"p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99)), "p999": float(np.percentile(x, 99.9)),
                                                         "max": float(x.max()), "f01": float((x > 0.01).mean()), "f05": float((x > 0.05).mean()), "khung": int(len(x))}
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(r, open(OUT, "w"), indent=1)
    w = ["# N1205 i8c — sàng lọc không nhãn: đầu FT-4v int8 theo tensor vs theo kênh (|Δp| so với fp32 trên cùng hs[0])", "",
         f"{len(ds)} tệp ({a.nvi} vi + {a.nen} en, fold 0 của cache/n1112_h1/ds.pkl), {giay:.0f} s âm; 3 seed fold 0; khung 20 ms, xác suất softmax thô (chưa làm trơn). Không dùng nhãn.", "",
         "Tiêu chí đặt trước (23:10): QUA nếu S(v) ≤ 0,5 S(q) và RTF đầu ≤ 0,30; chọn biến thể qua có S nhỏ nhất ⇒ chuỗi I8C đủ + cổng #468.", "",
         "## Thời gian đầu (CPU 1 luồng, process_time / giây âm / seed)", "", "| biến thể | RTF đầu |", "|---|---|"]
    w += [f"| {v} | {r['rtf'][v]:.4f} |" for v in V]
    w += ["", "## |Δp| so với fp32", "", "| biến thể | lg | cột | seed | p50 | p99 | p99,9 | max | >0,01 | >0,05 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, b in r["bien"].items():
        v, lg, c, s = k.split("|")
        w.append(f"| {v} | {lg} | {c} | {s} | {b['p50']:.5f} | {b['p99']:.5f} | {b['p999']:.5f} | {b['max']:.4f} | {b['f01']:.5f} | {b['f05']:.5f} |")
    def S(v: str) -> float:
        return float(np.mean([b["p999"] for k, b in r["bien"].items() if k.startswith(v + "|") and "|c1|" in k]))
    r["S"] = {v: S(v) for v in V[1:]}
    qua = [v for v in V[2:] if r["S"][v] <= 0.5 * r["S"]["q"] and r["rtf"][v] <= 0.30]
    chon = min(qua, key=lambda v: r["S"][v]) if qua else None
    json.dump(r, open(OUT, "w"), indent=1)
    w += ["", "## S(v) = TB p99,9 |Δp| cột ghép (3 seed × 2 ngôn ngữ)", "", "| biến thể | S | S / S(q) | RTF đầu |", "|---|---|---|---|"]
    w += [f"| {v} | {r['S'][v]:.5f} | {r['S'][v] / max(r['S']['q'], 1e-12):.2f} | {r['rtf'][v]:.4f} |" for v in V[1:]]
    w += ["", f"**Qua sàng:** {', '.join(qua) if qua else 'không biến thể nào'} ⇒ **chọn: {chon or '—'}**", ""]
    open(MD, "w").write("\n".join(w)); print(json.dumps({"qua": qua, "chon": chon, "rtf": r["rtf"]}))


if __name__ == "__main__":
    main()
