# -*- coding: utf-8 -*-
"""12/12 GEM2-A (CONTEXT #600, lanes/P4/moi_0612/BAO_GEM2_A.md): du lieu chung — nen W45, bang de cu, ghi cot xoa, thuoc P0.
Chi doc cay VA_i8du; ghi experts/P4/cache/n1212_gem2a/."""
import os, pickle, sys
import numpy as np
import pandas as pd
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1210/chac"), os.path.join(KHO, "experts/P4/n1211/w"), os.path.join(KHO, "experts/P4/n1211/wg")]
VA = "/data/work/longvnm/local/VA_i8du/experts/P4"; O = VA + "/oof"; FT8 = VA + "/cache/n1118_vong/ft8"
CD = os.path.join(KHO, "experts/P4/cache/n1212_gem2a"); os.makedirs(CD, exist_ok=True)
S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT = 0.02; RR = {"vi": "R1", "en": "R0"}
GOC = os.path.join(KHO, "experts/P4/n1212/gem2/goc")
W4 = os.path.join(KHO, "experts/P4/cache/n1211_w/rec_{lg}_w4_{R}_{s}.pkl")
_M = {}


def nap(p):
    if p not in _M:
        _M[p] = pickle.load(open(p, "rb"))
    return _M[p]


def goc(ten):
    import importlib.util
    sp = importlib.util.spec_from_file_location(ten, os.path.join(GOC, ten + ".py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def lg6(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def it():
    from experts.P4 import common as C
    if "it" not in _M:
        _M["it"] = C.items_nat()
    return _M["it"]


# ---------------------------------------------------------------- nen W45
def mk1_vi(rs):
    import w as Wm, wg
    G6 = _M.setdefault("g6", Wm.nap("_g6")); I = it()
    return [Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *wg.MK[I[r["id"]]["fold"]]) for r in rs]


def rec_w45(lg, s):
    k = ("w45", lg, s)
    if k not in _M:
        rs = pickle.load(open(W4.format(lg=lg, R=RR[lg], s=s), "rb")); _M[k] = mk1_vi(rs) if lg == "vi" else rs
    return _M[k]


def ids(lg):
    return [r["id"] for r in rec_w45(lg, S3[0])]


def rec_tag(tag, lg, s):
    """records cuoi cua mot PP (LEN da them o cache/n1212_gem2a/<tag>/), vi them MK1; thu tu = ids(lg)."""
    d = {r["id"]: r for r in pickle.load(open(os.path.join(CD, tag, f"rec_{lg}_{tag}_{RR[lg]}_{s}.pkl"), "rb"))}
    rs = [d[i] for i in ids(lg)]
    return mk1_vi(rs) if lg == "vi" else rs


def vec3(R):
    import chac as CH
    return np.stack([CH.vec(rs) for rs in R])


def xoa_bat(rs):
    """moi tep: (so thao tac xoa P4, so thao tac xoa co >= 1 dong xoa seg_match)."""
    from v6.natural import req_check as RC
    out = np.zeros((len(rs), 2), int)
    for j, r in enumerate(rs):
        if RC.constraint_reasons(r) is not None:
            continue
        X = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
        for e in (r.get("_m") or {}).get("edits") or []:
            if RC.edit_type(e) == "xoa" and RC.is_segment(e):
                out[j, 0] += 1; out[j, 1] += any(RC.seg_match(e, x, "xoa") for x in X)
    return out


def bang_cham(ten, NEW, g2="7b", B=500):
    """bang so nen W45 vs moi (NEW: {lg+'0', lg, lg+'_real', lg+'_fold'} ma tran vec [3, N, 16]); G1-G4 voi G2 so nen W45."""
    import chac as CH
    rng = np.random.default_rng(0); L = [f"## {ten}", "", "| lg | chỉ tiêu | nền W45 (3 nền) | mới (3 nền) | Δ TB | P(Δ > 0) |", "|---|---|---|---|---|---|"]; R = {}
    for lg in ("vi", "en"):
        X0, X1, real = NEW[lg + "0"], NEW[lg], NEW[lg + "_real"]; ir, ie = np.where(real)[0], np.where(~real)[0]
        W = np.zeros((B, len(real)))
        for b in range(B):
            np.add.at(W[b], rng.choice(ir, len(ir)), 1); np.add.at(W[b], rng.choice(ie, len(ie)), 1)
        for k in ("7a", "7b", "10P4", "11P4"):
            p0 = [float(CH.chi(X0[j].sum(0))[k]) for j in range(3)]; p1 = [float(CH.chi(X1[j].sum(0))[k]) for j in range(3)]
            d = np.mean([CH.chi(W @ X1[j])[k] - CH.chi(W @ X0[j])[k] for j in range(3)], 0); R[(lg, k)] = (p0, p1)
            L.append(f"| {lg} | {k} | {' / '.join('%.4f' % v for v in p0)} | {' / '.join('%.4f' % v for v in p1)} | {np.mean(p1) - np.mean(p0):+.4f} | {np.mean(d > 0):.2f} |")
        t0 = [int(X0[j][:, 0].sum()) for j in range(3)]; t1 = [int(X1[j][:, 0].sum()) for j in range(3)]; R[(lg, "that")] = (t0, t1)
        L.append(f"| {lg} | tệp thật bị báo | {' / '.join(map(str, t0))} | {' / '.join(map(str, t1))} | {np.mean(t1) - np.mean(t0):+.1f} | |")
    m = lambda lg, k, j: float(np.mean(R[(lg, k)][j]))  # noqa: E731
    g1 = all(m(lg, "that", 1) <= m(lg, "that", 0) + 1 for lg in ("vi", "en")); g2v = m("vi", g2, 1) >= m("vi", g2, 0) + 0.010
    g3 = all(m("vi", k, 1) >= m("vi", k, 0) - 0.005 for k in ("7a", "7b", "10P4", "11P4") if k != g2)
    g4 = m("en", "7b", 1) >= 0.65 and m("en", "10P4", 1) >= 0.78 and all(m("en", k, 1) >= m("en", k, 0) - 0.005 for k in ("7b", "10P4"))
    L += ["", f"G1 {'✓' if g1 else '✗'} · G2 ({g2} vi ≥ nền W45 + 0,010) {'✓' if g2v else '✗'} · G3 {'✓' if g3 else '✗'} · G4 {'✓' if g4 else '✗'}", ""]
    return L, R, dict(G1=g1, G2=g2v, G3=g3, G4=g4)


# ---------------------------------------------------------------- bang de cu
def bang_de_cu(s, lg="vi"):
    """DataFrame de cu nen s (BAO_GEM2_A §Chung). Cache cache/n1212_gem2a/bang_<lg>_<s>.pkl."""
    p = os.path.join(CD, f"bang_{lg}_{s}.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    from v6.natural import req_check as RC
    tab = nap(VA + "/cache/n1113_h6i8/ung.pkl"); n = len(tab["id"])
    F = np.stack([np.load(os.path.join(FT8, f"oof_ft_{t}.npy"))[:n] for t in ("w6b2", "w6b2_s1", "w6b2_s2")], 1)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}; vids = set(tab["id"][tab["vi"]].tolist())
    mu, h6, dep = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl"), nap(f"{O}/h6w6b2m3_{s}.pkl"), nap(f"{O}/q06i8d_{s}.pkl")
    v = nap(f"{O}/q06i8d_zw_{s}q.pkl") if lg == "vi" else {}
    I = it(); rows = []
    for r in rec_w45(lg, s):
        i = r["id"]; cm = np.asarray(mu[i], np.float32)[:, 1]; ch = np.asarray(h6[i], np.float32)[:, 1]; T = len(cm)
        c0 = np.asarray(v[i] if (lg == "vi" and i in vids and i in v) else dep[i], np.float32)[:, 1]
        J = [(RC.joint_of(e), float(e.get("fade_ms") or 0)) for e in (r.get("_m") or {}).get("edits") or [] if RC.edit_type(e) == "xoa" and RC.is_segment(e)]
        for t in X0.dinh(c0):
            t = int(t)
            if t >= T:
                continue
            k = key.get((i, t))
            for d in (1, -1, 2, -2):
                if k is not None:
                    break
                k = key.get((i, t + d))
            if k is None or not np.isfinite(F[k]).all():
                continue
            tc = (t + 0.5) * DT; dj = [(abs(tc - j), f) for j, f in J]; m = min(dj) if dj else (9e9, np.nan)
            rows.append((i, I[i]["fold"], s, lg, t, float(X0.lg(c0[t])), *F[k].tolist(), float(lg6(cm[t])), float(lg6(cm[t]) - lg6(ch[t])),
                         int(m[0] <= 0.5), int(r["expected"] == "01"), m[1] if m[0] <= 0.5 else np.nan, I[i]["wav"], k, r["expected"]))
    df = pd.DataFrame(rows, columns=["file", "fold", "nen", "lang", "t", "z_tang1", "logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2", "score_base", "mulcqg",
                                     "nhan_03", "la_tep_that", "crossfade_ms", "wav_path", "k", "expected"])
    df.to_pickle(p + ".tmp"); os.replace(p + ".tmp", p)
    return df


def cong_dir(s):
    """thu muc <id>.npy = logit cot xoa nen theo khung (--curve-dir cua M1), vi."""
    d = os.path.join(CD, f"cong_{s}")
    if not os.path.isdir(d):
        os.makedirs(d + ".tmp", exist_ok=True); mu = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl")
        for i in ids("vi"):
            np.save(os.path.join(d + ".tmp", f"{i}.npy"), lg6(np.asarray(mu[i], np.float32)[:, 1]).astype(np.float32))
        os.replace(d + ".tmp", d)
    return d


# ---------------------------------------------------------------- dua diem hoc vao cot
def anh_xa(r_tr, lb_tr, r_va):
    """logit moi = Q_base(F_r(r)): chi doi thu tu de cu, giu phan phoi logit de cu (BAO_GEM2_A)."""
    q = np.searchsorted(np.sort(r_tr), r_va, side="right") / len(r_tr)
    return np.quantile(lb_tr, np.clip(q, 0, 1))


def ghi_cot(s, df, col, ten):
    """df (vi, nen s) co cot `col` = logit moi tai de cu -> cache/n1212_gem2a/<ten>x_<s>.pkl {id: (T, 2) f16} (cot 0 = cot ghep nen, khong dung)."""
    mu = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl"); out = {}; nd = 0
    G = {i: g for i, g in df.groupby("file")}
    for i, x in mu.items():
        x = np.asarray(x, np.float32)
        if i not in G:
            out[i] = x.astype(np.float16); continue
        c = x[:, 1].copy(); nc = c.copy(); g = G[i]; Ds = set(g["t"].tolist())
        for t, L in zip(g["t"].to_numpy(), g[col].to_numpy()):
            p = float(sig(L)); nc[t] = p; nd += 1
            for d in (-1, 1):
                if 0 <= t + d < len(nc) and (t + d) not in Ds:
                    nc[t + d] = min(c[t + d] * p / max(c[t], 1e-9), p)
        out[i] = np.stack([x[:, 0], nc], 1).astype(np.float16)
    p = os.path.join(CD, f"{ten}x_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"ghi_cot {ten} {s}: {nd} de cu doi, {len(out)} tep -> {p}", flush=True)
    return p


def so_pp(tag):
    """records chuoi `tag` (+ MK1 vi) vs nen W45 -> (dong bang, R, G, phu) ; phu: xoa bat theo nen, Δ tep that vi theo fold (TB 3 nen)."""
    NEW = {}
    for lg in ("vi", "en"):
        b = [rec_w45(lg, s) for s in S3]; n = [rec_tag(tag, lg, s) for s in S3]
        NEW[lg + "0"], NEW[lg] = vec3(b), vec3(n); NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in b[0]])
        if lg == "vi":
            xb0 = [int(xoa_bat(x)[:, 1].sum()) for x in b]; xb1 = [int(xoa_bat(x)[:, 1].sum()) for x in n]
    fo = np.array([it()[i]["fold"] for i in ids("vi")])
    dfold = {k: float(np.mean([NEW["vi"][j][fo == k, 0].sum() - NEW["vi0"][j][fo == k, 0].sum() for j in range(3)])) for k in range(5)}
    dfold_n = {k: [int(NEW["vi"][j][fo == k, 0].sum() - NEW["vi0"][j][fo == k, 0].sum()) for j in range(3)] for k in range(5)}
    L, R, G = bang_cham(f"`{tag}` vs nền W45 (thước P0 cuối, TB 3 nền)", NEW)
    L += [f"- mối xoá vi bắt (seg_match): nền {xb0} → mới {xb1} (Δ TB {np.mean(xb1) - np.mean(xb0):+.1f})",
          f"- Δ tệp thật vi theo fold (TB 3 nền): {', '.join(f'f{k} {v:+.2f}' for k, v in dfold.items())}; theo nền: {dfold_n}", ""]
    return L, R, G, dict(xb0=xb0, xb1=xb1, dfold=dfold, dfold_n=dfold_n)
