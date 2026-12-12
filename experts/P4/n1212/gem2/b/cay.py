# -*- coding: utf-8 -*-
"""12/12 GEM2-B — CHAY TRONG CAY VA_i8du (job chep bang sed; GOC = kho goc, chi doc). Cach do khoa: lanes/P4/moi_0612/BAO_GEM2_B.md.
  bang --s S            bang de cu A1R tren bound W4 (moi dong ghep co nhan, vi + en) + 9 dac trung ghim bien Gemini M2 + du doan A1R W4 oof
                        -> cache/n1212_gem2b/bang_<s>.pkl
  q2b                   cau 2b tren 3 bang (dong A1R chon sai co san de cu trung)
  m2 --s S [--kiem]     M2: A1R long (pred_iou_base khong ro) + ranker cap Gemini trong fold -> proxy + records A2X + M2 (vi cong) -> rec_m2_<s>.pkl
                        --kiem: cung duong ma, boc = A1R W4 -> rec_m2kiem_<s>.pkl phai TRUNG rec_w4_<s>
  q5                    cau 5: tep that vi chi do cot ghep (W4 sau LEN) + phan ra thanh vien tai dinh"""
import argparse, importlib.util, os, pickle, sys
import numpy as np
import pandas as pd
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1126/kiem")]
from experts.P4 import giai_ma_hoc as GH  # noqa: E402
CD = os.path.join(KHO, "experts/P4/cache/n1212_gem2b"); S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT = 0.02
BOUND = "gt_p4_w6b2m3mulcqgw4_{s}_ns005"
EXT = ["g6_box_fit", "g6_in_mean", "g6_edge_s_jump", "g6_edge_e_jump", "xoa_at_s", "xoa_at_e", "xoa_min_both_edges", "mul_at_s", "mul_at_e"]
REL = [0] + [1 + 16 + k for k in range(9)]        # cot dung lam rel: pred_iou_base + 9 ext (khoa "pred_iou", "g6_", "xoa_", "mul_" cua Gemini)
_S = {}; _ID = {}; CUR = {}


def gem(n):
    f = {"m2": "step0_v2_m2_a1r_listwise_ranker.py", "m5": "step0_v2_m5_copymove_g6_disambiguator.py"}[n]
    sp = importlib.util.spec_from_file_location("gem_" + n, os.path.join(GOC, "experts/P4/n1212/gem2/goc", f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def lg_(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def nguon(s):
    """G6 (logit, 20 ms), mul = logit(xoa MULCQG) - logit(xoa h6w6b2m3) — nap mot lan moi nen."""
    if _S.get("s") != s:
        if "g6" not in _S:
            _S["g6"] = pickle.load(open(os.path.join(GOC, "experts/P4/cache/n1118_vong/ft8/day_ft_g6_tatca.pkl"), "rb"))
        a = pickle.load(open(os.path.join(KHO, f"experts/P4/oof/h6w6b2m3mulcqg_{s}.pkl"), "rb")); b = pickle.load(open(os.path.join(KHO, f"experts/P4/oof/h6w6b2m3_{s}.pkl"), "rb"))
        _S["mul"] = {i: (lg_(np.asarray(a[i], np.float32)[:, 1]) - lg_(np.asarray(b[i], np.float32)[:, 1])).astype(np.float32) for i in a if i in b}; _S["s"] = s


def ext(i, P, a, b):
    """= extract_boundary_signal_features cua Gemini cho MOT de cu (chi doi nguon mang: dict thay .npy). xoa = cot 1 bound (xac suat)."""
    o = np.zeros(9, np.float32); i0 = max(0, int(round(float(a) / DT))); i1 = max(i0 + 1, int(round(float(b) / DT)))
    g6 = _S["g6"].get(i)
    if g6 is not None and len(g6) > 4:
        g6 = np.asarray(g6, np.float32); j0, j1 = min(len(g6) - 1, i0), min(len(g6), i1); seg = g6[j0:j1]
        im = float(np.mean(seg)) if len(seg) > 0 else 0.0
        cl, cr = g6[max(0, j0 - 15):j0], g6[j1:min(len(g6), j1 + 15)]
        om = float(np.mean(np.concatenate([cl, cr]))) if (len(cl) + len(cr)) > 0 else 0.0
        o[1] = im; o[0] = (im - om) - 0.5 * (float(np.std(seg)) if len(seg) > 1 else 0.0)
        s_in = float(np.mean(g6[j0:min(len(g6), j0 + 5)])); s_out = float(np.mean(g6[max(0, j0 - 5):j0])) if j0 > 0 else om
        e_in = float(np.mean(g6[max(0, j1 - 5):j1])); e_out = float(np.mean(g6[j1:min(len(g6), j1 + 5)])) if j1 < len(g6) else om
        o[2], o[3] = s_in - s_out, e_in - e_out
    x = P[:, 1]
    if len(x) > 2:
        xs = float(np.max(x[max(0, i0 - 6):min(len(x), i0 + 7)])) if i0 - 6 < len(x) else 0.0
        xe = float(np.max(x[max(0, i1 - 6):min(len(x), i1 + 7)])) if i1 - 6 < len(x) else 0.0
        o[4], o[5], o[6] = xs, xe, min(xs, xe)
    m = _S["mul"].get(i)
    if m is not None and len(m) > 2:
        o[7] = float(np.max(m[max(0, i0 - 6):min(len(m), i0 + 7)])) if i0 - 6 < len(m) else 0.0
        o[8] = float(np.max(m[max(0, i1 - 6):min(len(m), i1 + 7)])) if i1 - 6 < len(m) else 0.0
    return np.nan_to_num(o, nan=0.0, posinf=20.0, neginf=-20.0)


def dac(bp, F, E):
    """[pred_iou_base | 16 dac trung A1R | 9 ext | rel x - max_nhom(x)] cho MOT nhom (= add_within_group_relative_features)."""
    X = np.column_stack([bp, F, E]).astype(np.float32)
    X = np.column_stack([X, X[:, REL] - X[:, REL].max(0, keepdims=True)])
    return np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0)


def ctx_of(bound, **kw):
    from v6.boundary import fuse9 as F9, fusion as Fu
    return F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS, **kw)


# ---------------------------------------------------------------- bang
def bang(a):
    import on_dinh as OD
    from v6.boundary import detect as D
    from experts.P4.do_dinh_vi import _edits03
    s = a.s; b = BOUND.format(s=s); nguon(s); ctx = ctx_of(b); t = GH._thr(ctx, 0.005); Z = pickle.load(open(OD.za1(b), "rb"))["models"]["khong_ft"]["oof"]
    ids = [i for i in ctx.ids if any(ty == "ghep" for _, ty in _edits03({"_m": ctx.items[i]["meta"]}))]
    R, F, E = [], [], []; g = 0
    for i in ids:
        P = ctx.PB[i]; dur, tg = len(P) * D.DT, ctx.t(t[0], i)
        Ed = [(e["start"], e["end"]) for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        vi = ctx.items[i]["set"] == "v6natvi"; vss = str(ctx.items[i]["meta"].get("source")) == "vss"
        for r in D.decode_file(P, (tg, ctx.t(t[1], i)), dur):
            if r.get("via") != "ranh_gioi_ghep":
                continue
            x, br, tt = GH.nhanh(r, P, dur, tg, GH.BASE_V3)
            ov = [GH._iou((x["start"], x["end"]), e) for e in Ed]; j = int(np.argmax(ov))
            if ov[j] <= 0:
                continue
            for (c0, c1), f in GH.de_cu(P, None, x, r, br, tt, tg):
                io = GH._iou((c0, c1), Ed[j]); me = max(abs(c0 - Ed[j][0]), abs(c1 - Ed[j][1]))
                R.append((g, i, ctx.fold[i], vi, vss, br, c0, c1, Ed[j][0], Ed[j][1], io, me)); F.append(f); E.append(ext(i, P, c0, c1))
            g += 1
    df = pd.DataFrame(R, columns=["group_id", "file", "fold", "vi", "vss", "br", "start", "end", "gt_start", "gt_end", "iou_gt", "max_err_gt"])
    F = np.nan_to_num(np.array(F, np.float32), nan=-1); E = np.array(E, np.float32)
    p = np.zeros(len(df))
    for k in range(5):
        m = (df["fold"] == k).to_numpy(); p[m] = Z[k].predict(F[m])
    df["p_a1r"] = p; df["hit_500ms"] = (df["max_err_gt"] <= 0.5 + 1e-9).astype(int); df["smooth_utility"] = df["iou_gt"] * np.exp(-df["max_err_gt"] / 0.5)
    os.makedirs(CD, exist_ok=True); pickle.dump({"df": df, "F": F, "E": E}, open(os.path.join(CD, f"bang_{s}.pkl"), "wb"))
    print(s, "dong", g, "de cu", len(df), "vi khong vss dong", df[df.vi & ~df.vss].group_id.nunique(), flush=True)


def nap_bang(s):
    return pickle.load(open(os.path.join(CD, f"bang_{s}.pkl"), "rb"))


# ---------------------------------------------------------------- q2b
def q2b(a):
    L = ["## Câu 2b — dòng ghép vi (không VSS, nhánh cổng A1R) A1R W4 chọn sai trong khi có đề cử trúng cả hai mép ≤ 500 ms", "",
         "| nền | dòng cổng | A1R trúng | có đề cử trúng | **sai mà có trúng** | trúng > chọn (= bằng): g6_box_fit | xoa_min_both_edges | min(mul_s, mul_e) | g6_in_mean |", "|---|---|---|---|---|---|---|---|---|"]
    for s in S3:
        B = nap_bang(s); df, E = B["df"], B["E"]; m = (df.vi & ~df.vss & df.br.isin(GH.GATE)).to_numpy(); n = ok = cs = 0; cmp = []
        for gid, grp in df[m].groupby("group_id", sort=False):
            loc = grp.index.to_numpy(); h = grp.hit_500ms.to_numpy(); p = grp.p_a1r.to_numpy(); c = int(np.argmax(p)); n += 1; ok += h[c]; cs += h.any()
            if h.any() and not h[c]:
                w = loc[np.where(h)[0][np.argmax(p[h == 1])]]; ch = loc[c]
                f = lambda r: (E[r, 0], E[r, 6], min(E[r, 7], E[r, 8]), E[r, 1])  # noqa: E731
                cmp.append([np.sign(u - v) for u, v in zip(f(w), f(ch))])
        c = np.array(cmp, float)
        L.append(f"| {s} | {n} | {ok} | {cs} | **{len(cmp)}** | " + " | ".join(f"{np.mean(c[:, q] > 0):.2f} (= {np.mean(c[:, q] == 0):.2f})" for q in range(4)) + " |")
    s = "\n".join(L); print(s); os.makedirs(os.path.join(CD, "out"), exist_ok=True); open(os.path.join(CD, "out", "q2b.md"), "w", encoding="utf-8").write(s + "\n")


# ---------------------------------------------------------------- m2
class Boc:
    """mo hinh fold k cho R10.patch: predict(X) voi X = [16 dac trung A1R | 9 ext]. Tep vi + clf -> diem Borda; con lai -> A1R W4."""
    def __init__(self, base, clf, n0=16):
        self.base, self.clf, self.n0 = base, clf, n0

    def predict(self, X):
        bp = self.base.predict(X[:, :self.n0])
        if self.clf is None or not CUR.get("vi"):
            return bp
        return _S["G"].score_group_pairwise(self.clf, dac(bp, X[:, :self.n0], X[:, self.n0:]))


def m2(a):
    import on_dinh as OD
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB, HistGradientBoostingClassifier as HGC
    s = a.s; b = BOUND.format(s=s); G = gem("m2"); _S["G"] = G; nguon(s)
    ZA = pickle.load(open(OD.za1(b), "rb")); Z = ZA["models"]["khong_ft"]["oof"]
    clf = {k: None for k in range(5)}; L = []
    if not a.kiem:
        B = nap_bang(s); df, F, E = B["df"], B["F"], B["E"]; fo = df["fold"].to_numpy(); y = df["iou_gt"].to_numpy(); u = df["smooth_utility"].to_numpy()
        tr = (df.vi & ~df.vss).to_numpy()                              # hoc ranker: vi natvi khong VSS
        gate = df.br.isin(GH.GATE).to_numpy(); pv = np.zeros(len(df)); hits = {"base": [0, 0], "new": [0, 0], "oracle": [0, 0]}; ious = {"base": [], "new": []}
        for k in range(5):
            bp = np.zeros(len(df))
            for j in range(5):                                        # pred_iou_base khong ro: A1R long (bo fold k va j) cho hang hoc fold j
                if j == k:
                    continue
                mj = fo == j; bp[mj] = HGB(**GH.HGB_KW).fit(F[(fo != k) & (fo != j)], y[(fo != k) & (fo != j)]).predict(F[mj])
            mk = fo == k; bp[mk] = Z[k].predict(F[mk])
            X = np.zeros((len(df), 1 + 16 + 9 + len(REL)), np.float32)
            for _, grp in df.groupby("group_id", sort=False):
                loc = grp.index.to_numpy(); X[loc] = dac(bp[loc], F[loc], E[loc])
            dtr = df[tr & (fo != k)]
            Xp, yp, wp = G.build_pairwise_dataset(dtr, X, u)
            clf[k] = HGC(max_depth=4, max_iter=150, l2_regularization=2.0, random_state=42).fit(Xp, yp, sample_weight=wp)
            for _, grp in df[tr & mk].groupby("group_id", sort=False):  # proxy cua script Gemini (moi nhom vi; kem nhanh cong)
                loc = grp.index.to_numpy(); sc = G.score_group_pairwise(clf[k], X[loc]); pv[loc] = sc
                cb, cn = loc[int(np.argmax(bp[loc]))], loc[int(np.argmax(sc))]; ga = int(gate[loc[0]])
                for nm, c in (("base", cb), ("new", cn)):
                    hits[nm][0] += df.hit_500ms[c]; hits[nm][1] += df.hit_500ms[c] * ga; ious[nm].append((df.iou_gt[c], ga))
                hits["oracle"][0] += df.hit_500ms[loc].max(); hits["oracle"][1] += df.hit_500ms[loc].max() * ga
            print(s, "fold", k, "cap", len(yp), flush=True)
        ib = np.array(ious["base"]); inw = np.array(ious["new"])
        L = [f"PROXY {s} (script Gemini, nhom vi khong VSS, truoc LEN / MK1): trung <= 500 ms base {hits['base'][0]} / moi {hits['new'][0]} / oracle {hits['oracle'][0]} "
             f"(nhanh cong: {hits['base'][1]} / {hits['new'][1]} / {hits['oracle'][1]}); IoU TB base {ib[:, 0].mean():.4f} moi {inw[:, 0].mean():.4f}; "
             f"nhanh cong IoU base {ib[ib[:, 1] == 1, 0].mean():.4f} moi {inw[inw[:, 1] == 1, 0].mean():.4f}"]
        print(L[0], flush=True)
    # giai ma: va de_cu (them 9 ext + dat CUR), mo hinh = Boc
    from v6.boundary import fuse9 as F9
    from experts.P4.n1011.k07_req10 import req10 as R10
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    o_init = F9.Ctx9.__init__

    def init(self, *k, **kw):
        o_init(self, *k, **kw)
        for i in self.ids:
            _ID[id(self.PB[i])] = (i, self.items[i]["set"] == "v6natvi")
    F9.Ctx9.__init__ = init
    de0 = GH.de_cu

    def de_cu(P, Fx, x, row0, br, t, th):
        i, vi = _ID[id(P)]; CUR["vi"] = vi
        return [((c0, c1), list(f) + ext(i, P, c0, c1).tolist()) for (c0, c1), f in de0(P, Fx, x, row0, br, t, th)]
    GH.de_cu = de_cu
    ZM = {**ZA, "models": {"khong_ft": {"oof": {k: Boc(Z[k], clf[k]) for k in range(5)}, "full": None}}}
    KCD.patch_a1 = lambda: R10.patch(None, ZM)
    o = OD.ghi_rec(b, OD.za1(b), f03s=(0.005,)); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
    ten = "m2kiem" if a.kiem else "m2"; p = os.path.join(CD, f"rec_{ten}_{s}.pkl"); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    ref = pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1211_w/rec_w4_{s}.pkl"), "rb"))
    key = lambda r: [(x.get("via"), round(float(x["start"]), 6), round(float(x["end"]), 6)) if x.get("start") is not None else (x.get("via"),) for x in r.get("rows") or []]  # noqa: E731
    for lg in d:
        rf = {r["id"]: r for r in ref[lg]}; nd = sum(key(r) != key(rf[r["id"]]) or r.get("final") != rf[r["id"]].get("final") for r in d[lg])
        L.append(f"{ten} {s} {lg}: {len(d[lg])} tep, {nd} tep khac rec_w4"); print(L[-1], flush=True)
    open(os.path.join(CD, f"{ten}_{s}.log"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    if a.kiem:
        assert all(x.endswith(", 0 tep khac rec_w4") for x in L), "KIEM M2: duong ma khong tai lap rec_w4"


# ---------------------------------------------------------------- q5
def q5(a):
    from experts.P4 import common as C
    from v6.natural import req_check as RC
    from v6.boundary import fuse9 as F9, fusion as Fu
    F9.PHAN_VI, Fu.TACH_XOA = "higher", True                          # nhu on_dinh.ghi_rec
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1116/ket_hop")); import kh as K
    os.environ["M01_CD"] = K.M01
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    assert TV.A1.CD == K.M01
    TAG = dict(zip(S3, ("bg", "bg_s1", "bg_s2"))); it = C.items_nat()
    tab = pickle.load(open(os.path.join(K.M01, "ung.pkl"), "rb")); key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    wh, zf = TV.nap_mem("wh"), TV.nap_mem("zf")
    out = {}; D = {}; L = ["## Câu 5 — tệp thật vi bị báo CHỈ do cột ghép (W4 sau LEN; W45 = + MK1 chỉ dời mép)", ""]

    def phan(s, i, spans):
        """phan ra tai dinh cot ghep W4 cua nen s trong cac khoang spans."""
        lv, add, W4, th = D[s]; c0 = np.asarray(W4[i], np.float32)[:, 0]; f = it[i]["fold"]; tl = {q: float(A1._lg(th[q][("vi", f)])) for q in th}; det = []
        for (u0, u1) in spans:
            a0 = int(u0 / DT); b0 = max(a0 + 1, int(np.ceil(u1 / DT))); t = a0 + int(np.argmax(c0[a0:b0]))
            k = next((key.get((i, t + d)) for d in (0, 1, -1, 2, -2) if key.get((i, t + d)) is not None), None)
            base = float(lv[k]) if k is not None else float("nan"); ad = [float(x_[k]) if k is not None else float("nan") for x_ in add]
            tong = base + sum(ad); sm = float(A1._lg(c0[t]))
            if sm < tl[0.004]:
                can = ["dưới ngưỡng đỉnh đơn ⇒ dòng do nhánh cặp cap_dai"]
            else:
                can = [nm for nm, v_ in zip(("wh", "zf", "w2b"), ad) if tong - v_ < tl[0.004]] or (["nền tự vượt"] if base >= tl[0.004] else ["cộng dồn"])
            det.append(dict(t=round((t + .5) * DT, 2), nen=round(base, 2), wh=round(ad[0], 2), zf=round(ad[1], 2), w2b=round(ad[2], 2), tong=round(tong, 2),
                            sau_mepd=round(sm, 2), nguong_004=round(tl[0.004], 2), nguong_005=round(tl[0.005], 2), can=can))
        return det

    fmt = lambda d_: (f"đỉnh {d_['t']} s: nền {d_['nen']} + wh {d_['wh']} + zf {d_['zf']} + w2b {d_['w2b']} = {d_['tong']} (sau MEPD {d_['sau_mepd']}); "  # noqa: E731
                      f"ngưỡng logit q0,4 % {d_['nguong_004']} / q0,5 % {d_['nguong_005']}; cần: {', '.join(d_['can'])}")
    SP = {}
    for s in S3:
        pre = {r["id"]: r for r in pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1211_w/rec_w4_{s}.pkl"), "rb"))["vi"]}
        post = pickle.load(open(os.path.join(GOC, f"experts/P4/cache/n1211_w/rec_vi_w4_R1_{s}.pkl"), "rb"))
        w2b = np.load(os.path.join(K.FBCD if TAG[s] == "bg" else K.CDK, f"oof_ft_{TAG[s]}.npy"))[: len(tab["id"])]
        v = pickle.load(open(os.path.join(KHO, f"experts/P4/oof/{s}h.pkl"), "rb")); W4 = pickle.load(open(os.path.join(KHO, f"experts/P4/oof/w4g0_{s}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = A1._lg(pv); M = [wh, zf, w2b]; ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in M], 0)
        add = [TV.he_so(tab, lv, ok, [m]) for m in M]; tot = TV.he_so(tab, lv, ok, M); assert np.allclose(sum(add), tot)
        ctx = ctx_of(BOUND.format(s=s), drop_real_src=("vss",)); th = {q: ctx.th("b0", {i: ctx.mb[i][0] for i in ctx.real}, q) for q in (0.004, 0.005)}
        D[s] = (lv, add, W4, th)
        k0 = {i: {(x.get("via"), x.get("start"), x.get("end")) for x in r.get("rows") or []} for i, r in pre.items()}
        lst = []
        for r in post:
            i = r["id"]
            if r["expected"] != "01" or RC.constraint_reasons(r) is not None or not RC.contrib(r)["k4"]:
                continue
            src = set()
            for x in RC.live_rows(r):
                kk = (x.get("via"), x.get("start"), x.get("end"))
                if x.get("via") == "ranh_gioi_ghep" or (RC.row_type(x) == "ghep" and RC.is_segment(x)):
                    src.add("len" if kk not in k0[i] else "ghep")
                elif RC.row_type(x) == "xoa" and RC.is_segment(x):
                    src.add("len" if kk not in k0[i] else "xoa")
            if src != {"ghep"}:
                continue
            sp = [(float(x["start"]), float(x["end"])) for x in RC.live_rows(r)]; SP.setdefault(i, sp)
            lst.append((i, it[i]["fold"], str(it[i]["meta"].get("source")), phan(s, i, sp)))
        out[s] = lst
    ids = {s: {x[0] for x in out[s]} for s in S3}
    for s in S3:
        L.append(f"### {s}: {len(out[s])} tệp (fold: {sorted(x[1] for x in out[s])})")
        for i, f, src, det in out[s]:
            L.append(f"- `{i}` fold {f} nguồn {src}, bị báo ở {'/'.join(q for q in S3 if i in ids[q])}")
            L += ["  - " + fmt(d_) for d_ in det]
        L.append("")
    x2 = ids["vft4vs2"] - ids["vft4v"] - ids["vft4vs1"]; L.append(f"Chỉ ở vft4vs2: {sorted(x2)} — fold {[it[i]['fold'] for i in sorted(x2)]}"); L.append("")
    L.append("### Tệp chỉ bị báo ở một phần nền: phân rã cùng khoảng dòng ở CẢ 3 nền"); L.append("")
    for i in sorted(set().union(*ids.values()) - set.intersection(*ids.values())):
        L.append(f"- `{i}` fold {it[i]['fold']}:")
        for s in S3:
            L += [f"  - {s}{' (báo)' if i in ids[s] else ''}: " + fmt(d_) for d_ in phan(s, i, SP[i])]
    s_ = "\n".join(L); print(s_); os.makedirs(os.path.join(CD, "out"), exist_ok=True); open(os.path.join(CD, "out", "q5.md"), "w", encoding="utf-8").write(s_ + "\n")
    pickle.dump(out, open(os.path.join(CD, "out", "q5.pkl"), "wb"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bang", "q2b", "m2", "q5"]); ap.add_argument("--s"); ap.add_argument("--kiem", action="store_true"); a = ap.parse_args()
    {"bang": bang, "q2b": q2b, "m2": m2, "q5": q5}[a.cmd](a)
