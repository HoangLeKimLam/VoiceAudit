# -*- coding: utf-8 -*-
"""12/12 GEM2-A M1R (#604 A; BAO_GEM2_A.md §M1R): bo thuc te = harness W45 (tt_wg.py --ung w45 tren tt_cur_wg.py) + M1.
CHAY TRONG CAY, chep (KHONG sed) vao <cay>/experts/P4/n1205/luoi_codec canh tt_wg.py / tt_cur_wg.py.
Doi: NAT natvi = g2a_m1x_vft4v; tep vi bo thuc te: sau luoi_tt.tang, de cu r["h6"]["D"] cham lai bang LR M1 cua fold tep (nen vft4v), anh xa phan vi.
  python tt_m1.py kiem                                   -> mo hinh fold hoc lai trung diem OOF #601
  python tt_m1.py --za1 Z --ten m1r --md M               (tham so chuyen cho tt_wg / tt_cur)"""
import collections, importlib.util, json, os, pickle, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"; KC = os.path.join(GOC, "experts/P4/cache/n1212_gem2a")
FTT = os.path.join(GOC, "experts/P4/cache/n1116_thuc_te/ft"); DT = 0.02
sp = importlib.util.spec_from_file_location("m1g", os.path.join(GOC, "experts/P4/n1212/gem2/goc/step0_v2_m1_tail_reranker.py")); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G)


def lg(p, e):
    p = np.clip(np.asarray(p, np.float64), e, 1 - e); return np.log(p / (1 - p))


def fit(cfg, X, df, tr):
    """= n1212/gem2/a/m1.py fit (nguyen van), tra (scaler, mo hinh)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    d = df.loc[tr]; d01 = d[d["la_tep_that"] == 1]
    fm = d01.groupby("file")["score_base"].idxmax().to_numpy(); thr = float(np.quantile(d01["score_base"].to_numpy(), 0.90))
    neg = np.unique(np.concatenate([fm, d01[d01["score_base"] >= thr].index.to_numpy()])); pos = d[d["nhan_03"] == 1].index.to_numpy()
    ids_ = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    wn = np.where(np.isin(neg, fm), 2.0, 1.0); sw = np.r_[np.full(len(pos), wn.sum() / max(1, len(pos))), wn]
    sc = StandardScaler().fit(X[ids_])
    m = LogisticRegression(C=cfg[1], max_iter=1000, random_state=42) if cfg[0] == "LR" else \
        HistGradientBoostingClassifier(max_depth=cfg[1], max_iter=100, learning_rate=0.05, l2_regularization=1.0, random_state=42)
    m.fit(sc.transform(X[ids_]), y, sample_weight=sw)
    return lambda Xn: m.decision_function(sc.transform(Xn))


def mo_hinh():
    df = pd.read_pickle(os.path.join(KC, "bang_vi_vft4v.pkl")).reset_index(drop=True)
    X, _ = G.build_tail_features(df.assign(t=df["t"] * DT), Path(os.path.join(KC, "cong_vft4v")))
    J = json.load(open(os.path.join(GOC, "experts/P4/n1212/gem2/a/out/m1_diem.json"))); ref = pd.read_pickle(os.path.join(KC, "m1_diem_vft4v.pkl"))
    M = {}; dmax = 0.0
    for f in range(5):
        tr, va = np.where(df["fold"] != f)[0], np.where(df["fold"] == f)[0]; m = fit(tuple(J[f"vft4v|{f}"]["chon"]), X, df, tr)
        dmax = max(dmax, float(np.abs(m(X[va]) - ref["score_rerank"].to_numpy()[va]).max()))
        M[f] = (m, np.sort(m(X[tr])), df["score_base"].to_numpy()[tr])
    print(f"M1 mo hinh fold (nen vft4v): max |diem OOF hoc lai - #601| = {dmax:.2e}", flush=True); assert dmax < 1e-9
    return M


def ap(M, i, f, P, pre, post, D, S, tmp, n):
    """cot xoa moi cua mot tep vi (post = sau MULCQG)."""
    T = len(post); rows = []
    for t in sorted(set(int(x) for x in D)):
        if t >= T:
            continue
        s = [float(x[min(t, len(x) - 1)]) for x in S]
        if not np.isfinite(s).all():
            n["thieu_seed"] += 1; continue
        rows.append(dict(file=i, nen="vft4v", t=t * DT, k=t, z_tang1=float(lg(P[t, 3], 1e-4)), logit_w2v_s0=s[0], logit_w2v_s1=s[1], logit_w2v_s2=s[2],
                         score_base=float(lg(post[t], 1e-6)), mulcqg=float(lg(post[t], 1e-6) - lg(pre[t], 1e-6))))
    if not rows:
        return post
    d = pd.DataFrame(rows); np.save(os.path.join(tmp, f"{i}.npy"), lg(post, 1e-6).astype(np.float32))
    X, _ = G.build_tail_features(d, Path(tmp)); os.remove(os.path.join(tmp, f"{i}.npy"))
    m, rs, lb = M[f]; Lm = np.quantile(lb, np.clip(np.searchsorted(rs, m(X), side="right") / len(rs), 0, 1))
    c = np.asarray(post, np.float32); nc = c.copy(); Ds = set(d["k"].tolist())
    for t, L in zip(d["k"], Lm):
        p = float(1 / (1 + np.exp(-L))); nc[t] = p; n["de_cu"] += 1
        for dd in (-1, 1):
            if 0 <= t + dd < len(nc) and (t + dd) not in Ds:
                nc[t + dd] = min(c[t + dd] * p / max(c[t], 1e-9), p)
    n["tep"] += 1
    return nc


def main():
    if sys.argv[1:2] == ["kiem"]:
        mo_hinh(); return
    M = mo_hinh()
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1205/tt_du")); import du
    for k, v in du.ENV.items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tt_cur_wg, luoi_tt as LT, tt
    tt_cur_wg.NAT = "g2a_m1x_vft4v"
    REG = {}; SD = {}; n = collections.Counter(); tmp = tempfile.mkdtemp()
    d0 = du.doc_P

    def doc_P(bo, ghep, goc=""):
        out = d0(bo, ghep, goc)
        for i, r in out.items():
            if isinstance(r, dict) and r.get("h6") is not None:
                REG[id(r["h6"]["D"])] = (bo, i, r)
        return out
    du.doc_P = doc_P
    t0 = LT.tang

    def tang(CB, c0, D, rs, z0_, pg, tg, nn):
        c = t0(CB, c0, D, rs, z0_, pg, tg, nn)
        if id(D) not in REG:
            n["khong_dang_ky"] += 1; return c
        bo, i, r = REG[id(D)]
        if bo not in SD:
            SD[bo] = [pickle.load(open(os.path.join(FTT, f"day_ft_{t_}_{bo}.pkl"), "rb")) for t_ in ("w6b2", "w6b2_s1", "w6b2_s2")]
        if any(i not in x for x in SD[bo]):
            n["thieu_day"] += 1; return c
        if ("tb", bo) not in SD:
            SD[("tb", bo)] = tt.tep_bo(bo)
        f = int(SD[("tb", bo)][i][2])
        return ap(M, i, f, np.asarray(r["P"], np.float32), np.asarray(c0, np.float32), c, D, [np.asarray(x[i], np.float32) for x in SD[bo]], tmp, n)
    LT.tang = tang
    sys.argv = [sys.argv[0], "--ung", "w45"] + sys.argv[1:]
    import tt_wg
    try:
        tt_wg.main()
    finally:
        print(f"M1R: {dict(n)}", flush=True)


if __name__ == "__main__":
    main()
