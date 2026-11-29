# -*- coding: utf-8 -*-
"""B2 tin hieu SOM (chi doc): OOF fold f cua W6B2 vs W6 tren CUNG hang tam_hn (AUC, pAUC@5 %), va diem W6B2 tren hang d (giu lai) cua fold f."""
import pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
f = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CD = "experts/P4/cache/n1118_vong/ft8"; n0 = 58328
T = pickle.load(open("experts/P4/cache/n1120_b2/tam_b2.pkl", "rb"))
b2 = np.load(f"{CD}/oof_w6b2_f{f}.npy"); w6 = np.load(f"{CD}/oof_w6_f{f}.npy")
sb2 = dict(zip(b2[:, 0].astype(int), b2[:, 1])); sw6 = dict(zip(w6[:, 0].astype(int), w6[:, 1]))
idx = np.array(sorted(i for i in sw6 if i in sb2 and i < n0))
y = T["y"][idx]; vi = T["vi"][idx]; nh = T["nhom"][idx]; neg_ok = (y == 0) & T["real"][idx] & ~(T["vss"][idx] & vi)
def pauc(yy, s, fm=0.05):
    a, b, _ = roc_curve(yy, s); m = a <= fm
    return np.trapezoid(np.r_[b[m], np.interp(fm, a, b)], np.r_[a[m], fm]) / fm
print(f"fold {f}: {len(idx)} hang chung (tam_hn)")
for lg, L in (("vi", vi), ("en", ~vi)):
    for g, G in (("(a)", nh == "a"), ("tat ca", np.ones(len(idx), bool))):
        m = L & G & ((y == 1) | neg_ok)
        if len(set(y[m])) < 2:
            continue
        a6 = np.array([sw6[i] for i in idx[m]]); a2 = np.array([sb2[i] for i in idx[m]])
        print(f"  {lg} {g:7s} n+ {int(y[m].sum()):5d} n- {int((y[m] == 0).sum()):6d} | AUC W6 {roc_auc_score(y[m], a6):.4f} W6B2 {roc_auc_score(y[m], a2):.4f} | pAUC@5% W6 {pauc(y[m], a6):.4f} W6B2 {pauc(y[m], a2):.4f}")
d = np.array([i for i in sb2 if i >= n0]); pe = np.array([sb2[i] for i in idx if T["y"][i] == 1 and not T["vi"][i]])
for k in ("rut_lang", "hoc_am_mien"):
    s = np.array([sb2[i] for i in d if T["kind"][i] == k])
    if len(s):
        print(f"  W6B2 tren hang d giu lai ({k}, n {len(s)}): trung vi logit {np.median(s):.2f}, p99 {np.quantile(s, .99):.2f}; > trung vi duong en ({np.median(pe):.2f}): {np.mean(s > np.median(pe)):.3f}")
