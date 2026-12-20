# h14 buoc 3 (phu): tach theo fade / so am tiet xoa; thanh dieu co giup DU DOAN F0 tu nhien khong (R2 tren ranh gioi tu nhien)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
D = pd.read_pickle("dau.pkl"); y = D.y.values; nat = y == 0
s = np.nan_to_num(np.abs(D.dF.values))
for nm, m in [("muot (fade 10 ms)", D.muot == True), ("cat cung", D.muot == False)] + [(f"xoa {k} am tiet", D.kd == k) for k in (1, 2, 3)]:
    sel = nat | m.fillna(False).values
    print(f"|dF| AUC {nm}: {roc_auc_score(y[sel], s[sel]):.3f} (n={int(m.sum())})")
print("gap trung vi (ms): tu nhien %.0f  xoa %.0f" % (1000 * D.gap[nat].median(), 1000 * D.gap[~nat].median()))
print("ty le co F0 hai phia: tu nhien %.2f  xoa %.2f" % (D.dF[nat].notna().mean(), D.dF[~nat].notna().mean()))
N = D[nat & D.onR.notna()].reset_index(drop=True); g = N.person.astype("category").cat.codes.values
T = ["tL", "tR", "cL", "cR"]
for nm, cols, cat in [("offL,slL,gap", ["offL", "slL", "gap"], []), ("+ thanh", ["offL", "slL", "gap", "mL"] + T, T), ("chi thanh", T, T)]:
    p = np.zeros(len(N))
    for tr, te in GroupKFold(5).split(N, groups=g):
        m = HR(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, categorical_features=[cols.index(c) for c in cat] or None).fit(N.iloc[tr][cols], N.iloc[tr].onR)
        p[te] = m.predict(N.iloc[te][cols])
    print(f"R2 du doan onR tu nhien ({nm}): {1 - np.mean((N.onR - p) ** 2) / np.var(N.onR):.3f}")
print("phan bo thanh (am tiet phai, tu nhien):", np.bincount(N.tR.astype(int), minlength=6) / len(N))
