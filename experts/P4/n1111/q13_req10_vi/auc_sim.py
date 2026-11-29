# -*- coding: utf-8 -*-
"""q13: AUC ung vien (dinh cot 0 a1.dinh, tep vi (b) khong VSS, y = cach mep ghep that <= 0,1 s) cua nen bag2 va sau tin hieu gia d (cung rng nhu don.py)."""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from experts.P4 import common as C
from experts.P4.n1111.m01_nen_vi import a1 as A1
from experts.P4.n1111.q13_req10_vi.q13 import nap_ctx
from experts.P4.n1111.q13_req10_vi.don import DS
from v6.natural import req_check as RC

s = sys.argv[1]
ctx, ids = nap_ctx(s)
vi = set(ids) | {i for i in ctx.real if ctx.lang[i] == "vi"}
rng = np.random.default_rng(12)
L, Y, E, Rl = [], [], [], []
for i in sorted(vi):
    c0 = ctx.PB[i][:, 0]
    J = [float(v) for e in ctx.items[i]["meta"].get("edits", []) if RC.is_segment(e) and RC.edit_type(e) == "ghep" for v in (e["start"], e["end"])]
    D = A1.dinh(c0); y = np.array([any(abs((t + .5) * C.DT - j) <= C.TOL for j in J) for t in D], float)
    eps = rng.standard_normal(len(D))
    L.append(A1._lg(c0[D])); Y.append(y); E.append(eps); Rl.append(np.full(len(D), bool(ctx.items[i]["real"])))
L, Y, E, Rl = map(np.concatenate, (L, Y, E, Rl))
tail = L >= np.log(0.5 / 0.5)
print(f"{s}: dinh {len(L)}, duong {int(Y.sum())}; AUC nen {roc_auc_score(Y, L):.4f}, AUC duoi (p>=0,5) {roc_auc_score(Y[tail], L[tail]):.4f}")
for d in DS:
    l2 = L + d * (d * Y + E) - d * d / 2
    print(f"  d {d}: AUC rieng {roc_auc_score(Y, d * Y + E):.3f}  AUC gop {roc_auc_score(Y, l2):.4f} (Δ {roc_auc_score(Y, l2) - roc_auc_score(Y, L):+.4f})  duoi {roc_auc_score(Y[tail], l2[tail]):.4f}")
