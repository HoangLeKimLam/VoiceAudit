# -*- coding: utf-8 -*-
"""11/12 GEM-A (CONTEXT #593): dung cot xoa moi cho PP3 / PP1 tu OOF nen MULCQG cua cay VA_i8du (CHI DOC), ghi vao KHO GOC cache/n1211_gema/.
Job cay chep cac pickle nay vao oof/ cua cay roi gt -> A1R -> records (gt.py).
  p3 --lg vi|en   PP3 (goc/step0_pp3): cot xoa = g(A; tA, 1,5) + g(B; tB, 2,0) + g(M + 0,6 * LEN * w_speech; tC, 3,5)
                  A = logit nen tang 1 (q06i8d_zw_<s>q vi / q06i8d_<s> en), B = logit h6w6b2m3 - A (thanh vien a2z/x1x/x1g/ft tai dinh),
                  M = logit h6w6b2m3mulcqg - logit h6w6b2m3 (MULCQG). LEN = ln(lambda* / theta_k) tai moi diem doi luoi cua Viterbi o 0,99 lambda*
                  (vi LEN7V: Viterbi troi D 12, theta = max tep that fold khac; en LEN2: theta = q 0,995). w_speech = exp(-d_huu_thanh / 0,25 s).
                  t* = p95 tep THAT (goc, khong VSS) cung ngon ngu, fold khac (tA moi khung; tB / tC khung co thanh phan != 0). Khong LEN sau giai ma.
                  -> cache/n1211_gema/p3_<lg>_<s>.pkl {id: (T,) f16 xac suat}
  p3gop           gop vi + en -> cache/n1211_gema/gemp3x_<s>.pkl {id: (T, 2) f16} (cot 0 = fbgme3 de giu hinh, gt chi lay cot 1)
  p1              PP1 (goc/step0_pp1) chi vi: router (L, M, R) tren logit cot ghep fbgme3 / cot xoa h6w6b2m3mulcqg, MFCC 1-12 CMVN tung tep,
                  LR hoc tung fold tren tep 03 natvi goc fold khac -> cache/n1211_gema/gemp1x_<s>.pkl (en = nen)
  thu             tu kiem: p3 tat nen (t = +inf, w_len 0) tai lap h6w6b2m3mulcqg (max |dp| < 2e-3)"""
import argparse, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
O = "/data/work/longvnm/local/VA_i8du/experts/P4/oof"
CD = os.path.join(KHO, "experts/P4/cache/n1211_gema"); S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT = 0.02
BETA = (1.5, 2.0, 3.5); W_LEN, TAU_D = 0.6, 0.25


def nap(p):
    return pickle.load(open(p, "rb"))


def lg_(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def clamp(u, tau, beta):
    """= goc/step0_pp3.concave_soft_clamp."""
    return np.where(u <= tau, u, tau + beta * np.log1p(np.maximum(0.0, u - tau) / max(beta, 1e-4)))


def items():
    from experts.P4 import common as C
    it = C.items_nat()
    lang = {i: ("vi" if d["set"] == "v6natvi" else "en" if d["set"] == "v6naten" else None) for i, d in it.items()}
    ref = {i for i, d in it.items() if d["real"] and d["cfg"] == "goc" and str((d["meta"] or {}).get("source")) != "vss"}
    return it, lang, ref


def thanh_phan(s, ids, lg):
    """{id: (A, B, M)} logit theo khung, do dai = h6w6b2m3mulcqg."""
    mu, h6, dep = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl"), nap(f"{O}/h6w6b2m3_{s}.pkl"), nap(f"{O}/q06i8d_{s}.pkl")
    v = nap(f"{O}/q06i8d_zw_{s}q.pkl") if lg == "vi" else {}
    u = nap("/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1113_h6i8/ung.pkl"); vids = set(u["id"][u["vi"]].tolist())   # = h6ft8: chi tep vi co de cu lay nen zw
    out = {}
    for i in ids:
        cm = lg_(np.asarray(mu[i], np.float32)[:, 1]); ch = lg_(np.asarray(h6[i], np.float32)[:, 1]); T = len(cm)
        a = np.asarray(dep[i], np.float32)[:T, 1].copy()
        if i in v and i in vids:
            x = np.asarray(v[i], np.float32)[:, 1]; m = min(T, len(x)); a[:m] = x[:m]
        A = lg_(a); out[i] = (A, ch - A, cm - ch)
    return out


# ---------------------------------------------------------------- LEN noi tuyen
def len_mod(lg):
    if lg == "vi":
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len4")); import len4 as L4
        L4.D = 12; L = L4.L; Q = nap(os.path.join(KHO, "experts/P4/cache/n1209_len7/q_vi.pkl")); qth = 1.0
    else:
        sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len2")); import len2 as L
        Q = nap(os.path.join(KHO, "experts/P4/cache/n1209_len2/q_en.pkl")); qth = 0.995
    return L, Q, qth


def len_su_kien(lg, ids, it, ref):
    """-> ({id: [(t giay, ln lambda*)]}, {fold: ln theta_k}). theta_k nhu chac.cham (tep that cua records nen, fold khac)."""
    L, Q, qth = len_mod(lg); ls, ev = {}, {}
    for i in ids:
        if i in Q and Q[i][0] >= L.G0:
            u = Q[i][1].astype(np.float64); lam = L.lam_sao(u); ls[i] = lam
            if lam > 1.0:
                hop = Q[i][2] if len(Q[i]) > 2 else L.HOP
                tt = []
                for typ, t1, t2 in L.su_kien(L.vit(u, 0.99 * lam), u, hop):
                    tt += [t1] if typ == "xoa" else [t1, t2]
                ev[i] = [(t, float(np.log(lam))) for t in tt]
        elif i in ref:
            ls[i] = 0.0
    rs0 = nap(f"/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1206_bac1/rec_mulcqg_{S3[0]}.pkl")[lg]
    real = [r["id"] for r in rs0 if r["expected"] == "01"]
    th = {k: float(np.quantile([ls.get(i, 0.0) for i in real if it[i]["fold"] != k], qth, method="higher")) for k in range(5)}
    return ev, {k: float(np.log(max(v, 1e-9))) for k, v in th.items()}


def w_speech(v):
    """exp(-khoang cach toi khung huu thanh / 0,25 s) (= goc/step0_pp3.distance_to_voiced_sec)."""
    idx = np.arange(len(v)); vi_ = idx[v]
    if not len(vi_):
        return np.zeros(len(v))
    pos = np.searchsorted(vi_, idx)
    dr = np.where(pos < len(vi_), np.abs(vi_[np.minimum(pos, len(vi_) - 1)] - idx), len(v))
    dl = np.where(pos > 0, np.abs(idx - vi_[np.maximum(pos - 1, 0)]), len(v))
    return np.exp(-np.minimum(dl, dr) * DT / TAU_D)


def p3(a, tat=False):
    it, lang, ref = items(); os.makedirs(CD, exist_ok=True)
    ids = [i for i in nap(f"{O}/h6w6b2m3mulcqg_{S3[0]}.pkl") if lang.get(i) == a.lg]
    ev, lth = ({}, {}) if tat else len_su_kien(a.lg, ids, it, ref)
    V = nap(os.path.join(CD, "dac.pkl")) if ev else {}
    print(a.lg, len(ids), "tep;", len(ev), "tep co su kien LEN; ln theta", {k: round(v, 2) for k, v in lth.items()}, flush=True)
    for s in S3:
        TP = thanh_phan(s, ids, a.lg); out = {}
        Cc = {}
        for i in ids:
            A, B, M = TP[i]; c = M.copy()
            for t, l in ev.get(i, []):
                f = min(int(t / DT), len(c) - 1); c[f] += W_LEN * (l - lth[it[i]["fold"]]) * w_speech(np.asarray(V[i]["v"], bool))[f]
            Cc[i] = c
        tau = {}
        for k in range(5):
            r = [i for i in ids if i in ref and it[i]["fold"] != k]
            pa = np.concatenate([TP[i][0] for i in r]); pb_ = np.concatenate([TP[i][1] for i in r]); pc = np.concatenate([Cc[i] for i in r])
            tau[k] = (np.inf, np.inf, np.inf) if tat else tuple(float(np.percentile(x[np.abs(x) > 1e-6] if j else x, 95.0)) if (np.abs(x) > 1e-6).any() else np.inf
                                                                for j, x in enumerate((pa, pb_, pc)))
        for i in ids:
            A, B, M = TP[i]; t = tau[it[i]["fold"]]
            out[i] = sig(clamp(A, t[0], BETA[0]) + clamp(B, t[1], BETA[1]) + clamp(Cc[i], t[2], BETA[2])).astype(np.float16)
        print(s, "tau theo fold", {k: tuple(round(x, 2) for x in v) for k, v in tau.items()}, flush=True)
        if tat:
            mu = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl"); d = max(float(np.abs(out[i].astype(np.float32) - np.asarray(mu[i], np.float32)[:, 1]).max()) for i in ids)
            print("thu", a.lg, s, "max |dp|", d, flush=True); assert d < 2e-3
            continue
        p = os.path.join(CD, f"p3_{a.lg}_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


def gop(tag):
    def f(a):
        for s in S3:
            g = nap(f"{O}/fbgme3_{s}.pkl"); x = {}
            for lg in ("vi", "en"):
                x.update(nap(os.path.join(CD, f"{tag}_{lg}_{s}.pkl")))
            out = {i: np.stack([np.asarray(g[i], np.float32)[:len(c), 0], c.astype(np.float32)], 1).astype(np.float16) for i, c in x.items()}
            assert len(out) == len(g), (len(out), len(g))
            p = os.path.join(CD, f"gem{tag}x_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, len(out), "->", p, flush=True)
    return f


# ---------------------------------------------------------------- PP1
GAMMA, ALPHA, BETA_R, HALO = 1.35, 3.5, 1.2, 6


def env(V, i):
    """MFCC 1-12, CMVN tung tep (dien giai: MFCC tho bi c0 / trung binh lan at cosine)."""
    m = np.asarray(V[i]["mfcc"], np.float32)[:, 1:]; return (m - m.mean(0)) / (m.std(0) + 1e-6)


def doan_giai_ma(s):
    """PP1b (#594): {id: [(i0, i1)]} dong GHEP da giai ma (A2X + A1R, records truoc LEN cua cay n1206_bac1/rec_mulcqg_<s>), tep natvi (b)."""
    from v6.natural import req_check as RC
    out = {}
    for r in nap(f"/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1206_bac1/rec_mulcqg_{s}.pkl")["vi"]:
        out[r["id"]] = [(int(float(x["start"]) / DT), int(float(x["end"]) / DT)) for x in RC.live_rows(r) if x.get("via") == "ranh_gioi_ghep" and RC.is_segment(x)]
    return out


def p1(a):
    from sklearn.linear_model import LogisticRegression
    import importlib.util
    sp = importlib.util.spec_from_file_location("pp1", os.path.join(KHO, "experts/P4/n1211/gem/goc/step0_pp1_cross_channel_router.py")); G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G)
    it, lang, ref = items(); V = nap(os.path.join(CD, "dac.pkl"))
    ids = [i for i in nap(f"{O}/h6w6b2m3mulcqg_{S3[0]}.pkl") if lang.get(i) == "vi"]
    tr03 = [i for i in ids if it[i]["cfg"] == "goc" and str((it[i]["meta"] or {}).get("source")) != "vss" and not it[i]["real"]]
    from v6.natural import req_check as RC
    gt = {i: [(e, RC.edit_type(e)) for e in (it[i]["meta"] or {}).get("edits") or [] if RC.edit_type(e) in ("ghep", "xoa") and RC.is_segment(e)] for i in tr03}
    for s in S3:
        mu, g = nap(f"{O}/h6w6b2m3mulcqg_{s}.pkl"), nap(f"{O}/fbgme3_{s}.pkl")
        SG = {i: lg_(np.asarray(g[i], np.float32)[:, 0]) for i in ids}; SX = {i: lg_(np.asarray(mu[i], np.float32)[:, 1]) for i in ids}
        out = {}; n = {"chan": 0, "doi": 0, "dao": 0}; info = {}; DG = doan_giai_ma(s) if a.b else None
        for k in range(5):
            r01 = [i for i in ids if i in ref and it[i]["fold"] != k]
            tgh = float(np.quantile([SG[i].max() for i in r01], 0.995, method="higher"))
            X, y = [], []
            for i in tr03:
                if it[i]["fold"] == k or not gt[i]:
                    continue
                E, v, sg, sx = env(V, i), np.asarray(V[i]["v"], bool), SG[i], SX[i]
                for e, t in gt[i]:
                    if t == "ghep":
                        i0, i1 = int(float(e["start"]) / DT), min(int(float(e["end"]) / DT), len(sg) - 1)
                        X.append(G.compute_lmr_topology_features(sg, sx, E, v, i0, i1)); y.append(1)
                    else:
                        mid = int(0.5 * (float(e["start"]) + float(e["end"])) / DT)
                        X.append(G.compute_lmr_topology_features(sg, sx, E, v, max(0, mid - 5), min(len(sg) - 1, mid + 5))); y.append(0)
            clf = LogisticRegression(C=1.0, max_iter=500).fit(np.asarray(X), np.asarray(y)); info[k] = (round(tgh, 3), len(y), int(sum(y)))
            for i in ids:
                if it[i]["fold"] != k:
                    continue
                sg, sx = SG[i], SX[i].copy(); E, v = env(V, i), np.asarray(V[i]["v"], bool)
                if a.b:                                                     # PP1b: doan = dong ghep da giai ma; dinh ghep = max logit cot ghep trong [i0 - 2, i1 + 2]
                    dd = [(i0, min(i1, len(sg) - 1)) for i0, i1 in DG.get(i, []) if i0 < len(sg)]
                    dd = [(i0, i1, float(sg[max(0, i0 - 2):i1 + 3].max())) for i0, i1 in dd if i1 >= i0]
                else:
                    dd = G.extract_ghep_intervals(sg, tgh * 0.85)
                for i0, i1, pk in dd:
                    n["dao"] += 1; f = G.compute_lmr_topology_features(sg, SX[i], E, v, i0, i1); p = float(clf.predict_proba(f[None])[0, 1]); rho = f[0]
                    if pk >= tgh and p > 0.7 and rho > GAMMA:
                        n["chan"] += 1
                        for ed in (i0, i1):
                            lo, hi = max(0, ed - HALO), min(len(sx), ed + HALO + 1); sx[lo:hi] -= ALPHA * p
                    elif p < 0.3 and rho < 1.15 and (i1 - i0) <= 25:
                        n["doi"] += 1; mid = (i0 + i1) // 2; lo, hi = max(0, mid - 3), min(len(sx), mid + 4); sx[lo:hi] += BETA_R * (1.0 - p)
                out[i] = sig(sx).astype(np.float32)
        print(s, "fold (tau_g, n hoc, n ghep)", info, n, flush=True)
        for i in g:
            if i not in out:
                out[i] = np.asarray(mu[i], np.float32)[:, 1]
        res = {i: np.stack([np.asarray(g[i], np.float32)[:len(c), 0], c], 1).astype(np.float16) for i, c in out.items()}
        p = os.path.join(CD, f"gemp1{'b' if a.b else ''}x_{s}.pkl"); pickle.dump(res, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, len(res), "->", p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["p3", "p3gop", "p1", "thu"]); ap.add_argument("--lg", default="vi"); ap.add_argument("--b", action="store_true"); a = ap.parse_args()
    if a.cmd == "thu":
        p3(a, tat=True)
    else:
        {"p3": p3, "p3gop": gop("p3"), "p1": p1}[a.cmd](a)
