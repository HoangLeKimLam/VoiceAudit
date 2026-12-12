# -*- coding: utf-8 -*-
"""05/12 i8g: (1) RTF dau FT-4v 12 tang fp32 vs int8 tren hs[0] co san (CPU 1 luong torch, fold 0, --n tep vi cua cache/n1112_h1/ds.pkl);
(2) |dp| cot ghep (cot 0) int8 − fp32 tren MOI khung OOF du tep (VA_i8du boundary_oof_ft4v{h,q}_f0..4).
  python experts/P4/n1205/ft_i8/rtf.py [--n 60] -> experts/P4/cache/n1205_ft_i8/rtf.json"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as Q  # noqa: E402

I8C = "/data/work/longvnm/local/VA_i8du/.tmp_v6/cache"
OUT = os.path.join(KHO, "experts", "P4", "cache", "n1205_ft_i8", "rtf.json")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); a = ap.parse_args()
    import torch
    torch.set_num_threads(1); sys.path.insert(0, Q.HT)
    from v6.product.fthead import FTHead
    mq, L12, ln, fx = Q.nap(1); ck = os.path.join(Q.CACHE, "ft_ft4v_f0.pt")
    Hh, Hq = FTHead(ck, L12, ln, int8=False), FTHead(ck, L12, ln, int8=True)
    ds = [x for x in pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1112_h1", "ds.pkl"), "rb")) if x[2]["lang"] == "vi"][: a.n]
    th = tq = giay = 0.0
    for i, wav, _, _ in ds:
        y = Q.doc(wav); giay += len(y) / Q.SR
        n, L, ov = len(y), int(Q.CHUNK_S * Q.SR), int(Q.OVL_S * Q.SR)
        for s0 in (list(range(0, max(1, n - ov), L - ov)) or [0]):
            seg = y[s0:s0 + L]
            if len(seg) < Q.SR // 2:
                break
            with torch.no_grad():
                h0 = mq(fx(seg.astype(np.float32), sampling_rate=Q.SR, return_tensors="pt").input_values, output_hidden_states=True).hidden_states[0]
                t0 = time.process_time(); Hh.chunk_probs(h0); t1 = time.process_time(); Hq.chunk_probs(h0); t2 = time.process_time()
            th += t1 - t0; tq += t2 - t1
    d = []
    for k in range(5):
        H = pickle.load(open(os.path.join(I8C, f"boundary_oof_ft4vh_f{k}.pkl"), "rb")); q = pickle.load(open(os.path.join(I8C, f"boundary_oof_ft4vq_f{k}.pkl"), "rb"))
        for i in H:
            if i in q:
                n = min(len(H[i]), len(q[i])); d.append(np.abs(np.asarray(H[i], np.float32)[:n, 0] - np.asarray(q[i], np.float32)[:n, 0]))
    d = np.concatenate(d)
    r = {"n": len(ds), "giay": giay, "t_h": th, "t_q": tq, "dp50": float(np.percentile(d, 50)), "dp95": float(np.percentile(d, 95)), "dpmax": float(d.max()), "khung": int(len(d))}
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(r, open(OUT, "w"), indent=1); print(r)


if __name__ == "__main__":
    main()
