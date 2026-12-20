# h14 tham do buoc 2: tu tao xoa kieu nguoi (claude_sua_tay.bien + ap_mot, cat o cho lang truoc tu, 50 % fade 10 ms) tren tep that;
# dac trung thanh dieu / truong do tai moi noi vs moi ranh gioi am tiet tu nhien (cung thu tuc bien()); AUC theo nhom nguoi noi.
import json, os, sys, time, unicodedata
import numpy as np, soundfile as sf, parselmouth
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
from experts.P4.claude_sua_tay import bien, ap_mot, SR
from sklearn.ensemble import HistGradientBoostingRegressor as HR, HistGradientBoostingClassifier as HC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(OUT, "asr.json"), encoding="utf-8"))
rng = np.random.default_rng(14)
TM = {"̀": 1, "́": 2, "̉": 3, "̃": 4, "̣": 5}


def tone(s):
    d = unicodedata.normalize("NFD", s)
    t = next((TM[c] for c in d if c in TM), 0)
    return t, int(s.endswith(("p", "t", "c", "ch")))


def pitch(y):
    p = parselmouth.Sound(y.astype(np.float64), SR).to_pitch_ac(time_step=0.01, pitch_floor=65, pitch_ceiling=450)
    f = p.selected_array["frequency"]; t = p.xs()
    return t, f


def feat(t, st, v, c, l0, r1, wl, wr, medvd):
    """dac trung tai moc c; am tiet trai [l0, c], phai [c, r1]."""
    L = np.where((t >= l0) & (t < c) & v)[0]; R = np.where((t >= c) & (t < r1) & v)[0]
    o = dict(offL=np.nan, slL=np.nan, onR=np.nan, slR=np.nan, mL=np.nan, mR=np.nan, gap=np.nan, vdL=len(L) * 0.01 / medvd, vdR=len(R) * 0.01 / medvd)
    if len(L) >= 3:
        o["offL"] = np.median(st[L[-4:]]); o["mL"] = st[L].mean()
        if len(L) >= 6: o["slL"] = np.polyfit(t[L[-8:]], st[L[-8:]], 1)[0]
    if len(R) >= 3:
        o["onR"] = np.median(st[R[:4]]); o["mR"] = st[R].mean()
        if len(R) >= 6: o["slR"] = np.polyfit(t[R[:8]], st[R[:8]], 1)[0]
    if len(L) and len(R): o["gap"] = t[R[0]] - t[L[-1]]
    o["dF"] = o["onR"] - o["offL"]
    (o["tL"], o["cL"]), (o["tR"], o["cR"]) = tone(wl), tone(wr)
    return o


rows = []
t0 = time.time()
for fid, it in A.items():
    W = it["tu"]; n = len(W)
    if n < 12: continue
    x, sr = sf.read(it["wav"], dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    t, f = pitch(x); v = f > 0
    if v.sum() < 50: continue
    med = np.median(f[v]); st = 12 * np.log2(np.maximum(f, 1) / med)
    B = {k: bien(x, W, k) for k in range(1, n)}
    vd = [((t >= W[k][1]) & (t < W[k][2]) & v).sum() * 0.01 for k in range(n)]
    medvd = max(0.05, float(np.median([d for d in vd if d > 0])))
    for k in range(2, n - 1):                    # ranh gioi tu nhien truoc am tiet k
        o = feat(t, st, v, B[k], W[k - 1][1], W[k + 1][1], W[k - 1][0], W[k][0], medvd)
        rows.append(dict(o, fid=fid, person=it["person"], y=0, k=k, kind="tu_nhien"))
    for _ in range(4):                           # 4 ban xoa doc lap / tep
        kd = int(rng.integers(1, 4)); i = int(rng.integers(2, n - kd - 2))
        a, b = B[i], B[i + kd]
        if b - a < 0.1: continue
        muot = bool(rng.random() < 0.5)
        y, _, _ = ap_mot(x, "xoa", a, b, None, muot)
        ty, fy = pitch(y); vy = fy > 0; sty = 12 * np.log2(np.maximum(fy, 1) / med)
        r1 = W[i + kd + 1][1] - (b - a)
        o = feat(ty, sty, vy, a, W[i - 1][1], r1, W[i - 1][0], W[i + kd][0], medvd)
        rows.append(dict(o, fid=fid, person=it["person"], y=1, k=i, kind="xoa", kd=kd, muot=muot))
print(f"{len(rows)} dong, {time.time()-t0:.0f} s", flush=True)

import pandas as pd
D = pd.DataFrame(rows)
D.to_pickle(os.path.join(OUT, "dau.pkl"))
g = D["person"].astype("category").cat.codes.values
y = D["y"].values
nat = y == 0
gkf = list(GroupKFold(5).split(D, y, g))


def resid(target, cols, cat=()):
    r = np.full(len(D), np.nan)
    for tr, te in gkf:
        tr = tr[nat[tr] & D[target].notna().values[tr]]
        m = HR(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, categorical_features=[cols.index(c) for c in cat] or None).fit(D.iloc[tr][cols], D.iloc[tr][target])
        r[te] = D.iloc[te][target].values - m.predict(D.iloc[te][cols])
    return r


def sup(cols, cat=()):
    p = np.zeros(len(D))
    for tr, te in gkf:
        m = HC(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, categorical_features=[cols.index(c) for c in cat] or None).fit(D.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(D.iloc[te][cols])[:, 1]
    return p


def tpr(s, fpr):
    th = np.quantile(s[nat], 1 - fpr); return float((s[~nat] > th).mean())


def bao(ten, s):
    s = np.nan_to_num(np.asarray(s, float), nan=0.0)
    con = D["gap"].fillna(1).values < 0.08
    out = dict(ten=ten, auc=roc_auc_score(y, s))
    out["auc_gap<80ms"] = roc_auc_score(y[con], s[con]) if (y[con].sum() > 5) else np.nan
    out["auc_gap>=80ms"] = roc_auc_score(y[~con], s[~con])
    out["tpr@5%"] = tpr(s, 0.05); out["tpr@1%"] = tpr(s, 0.01)
    # cap: moi noi vs CUNG VI TRI tren tep goc (ranh gioi tu nhien truoc am tiet i)
    idx = {(f, k): j for j, (f, k, yy) in enumerate(zip(D.fid, D.k, y)) if yy == 0}
    w = [float(s[j] > s[idx[(f, k)]]) + 0.5 * float(s[j] == s[idx[(f, k)]]) for j, (f, k, yy) in enumerate(zip(D.fid, D.k, y)) if yy == 1 and (f, k) in idx]
    out["thang_cap"] = float(np.mean(w))
    return out


T = ["tL", "tR", "cL", "cR"]
R = []
R.append(bao("|dF| tho (khong thanh)", np.abs(D["dF"])))
R.append(bao("|du onR| ~ offL,slL,gap (khong thanh)", np.abs(resid("onR", ["offL", "slL", "gap"]))))
R.append(bao("|du onR| ~ + thanh trai/phai (carryover co thanh)", np.abs(resid("onR", ["offL", "slL", "gap", "mL"] + T, cat=T))))
R.append(bao("|du offL| ~ mL,tL,cL,tR,cR,gap (anticipatory co thanh)", np.abs(resid("offL", ["mL", "slL", "gap"] + T, cat=T))))
R.append(bao("|du vdL| ~ gap,tL,cL,slL (keo dai cuoi)", np.abs(resid("vdL", ["gap", "slL", "tL", "cL", "offL"], cat=["tL", "cL"]))))
R.append(bao("|du gap| ~ vdL,slL,offL,tL,cL (khoang ngung theo keo dai)", np.abs(resid("gap", ["vdL", "slL", "offL", "tL", "cL"], cat=["tL", "cL"]))))
F0c = ["offL", "slL", "onR", "slR", "mL", "mR", "dF"]
R.append(bao("HGB co giam sat: F0 (khong thanh, khong gap/dur)", sup(F0c)))
R.append(bao("HGB co giam sat: F0 + thanh", sup(F0c + T, cat=T)))
R.append(bao("HGB co giam sat: gap + truong do", sup(["gap", "vdL", "vdR"])))
R.append(bao("HGB co giam sat: tat ca, khong thanh", sup(F0c + ["gap", "vdL", "vdR"])))
R.append(bao("HGB co giam sat: tat ca + thanh", sup(F0c + ["gap", "vdL", "vdR"] + T, cat=T)))
Rt = pd.DataFrame(R)
pd.set_option("display.width", 250)
print(f"n tu_nhien {int(nat.sum())}, xoa {int((~nat).sum())}, tep {D.fid.nunique()}, nguoi {D.person.nunique()}; gap<80ms: tu_nhien {(D.gap[nat]<0.08).mean():.2f} xoa {(D.gap[~nat]<0.08).mean():.2f}")
print(Rt.round(3).to_string(index=False))
Rt.to_csv(os.path.join(OUT, "ket_qua.csv"), index=False)
print(f"tong {time.time()-t0:.0f} s")
