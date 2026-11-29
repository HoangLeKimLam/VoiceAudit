# -*- coding: utf-8 -*-
"""r2_xoa B5: kiem gia dinh q04 §2 (Gauss, doc lap) bang thanh vien THAT: Delta AUC ung vien (vi + en, duong = cach moc xoa <= 0,1 s,
am = ung vien tep that, vi bo VSS) cua s + lam*z, de doi chieu Delta 7b do that (tran.py) voi Delta 7b ma duong q04 du doan cho cung Delta AUC.
python auc_ung.py <nen> ten@lam ..."""
import os, pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.argv, args = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tran as T  # noqa: E402
lab = np.load(os.path.join(T.X1.CD, "lab_x.npz"))["yx"]
nen = args[0]
v = pickle.load(open(os.path.join(T.C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(T.TAB["id"], T.TAB["t"])])
lv = T.X0.lg(pv); that = T.TAB["real"] & (pv >= T.X0.SAN)
m = (pv >= T.X0.SAN) & ((lab == 1) | (T.TAB["real"] & ~(T.TAB["vss"] & T.TAB["vi"])))
for arg in args[1:]:
    ten, lam = arg.split("@"); lam = float(lam); Z = np.full(len(pv), np.nan)
    for vi in (True, False):
        L = T.TAB["vi"] == vi; ref = that & L & ~(T.TAB["vss"] & vi)
        Z[L] = np.nanmean([T.zs(T.SRC[k], lv, ref) for k in T.BIEN[ten][0 if vi else 1]], 0)[L]
    k = m & ~np.isnan(Z); new = lv + lam * Z
    r = [f"{lg} {roc_auc_score(lab[k & s], lv[k & s]):.3f} -> {roc_auc_score(lab[k & s], new[k & s]):.3f}" for lg, s in (("vi", T.TAB["vi"]), ("en", ~T.TAB["vi"]), ("vi+en", np.ones(len(k), bool)))]
    print(f"| {nen} | {ten} λ {lam} | n {k.sum()} (+{lab[k].sum()}) | " + " | ".join(r) + " |", flush=True)
