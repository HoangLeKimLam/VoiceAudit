# -*- coding: utf-8 -*-
"""06/12 luong D1S «chong H6 hoc them z luoi va cot ghep lan can» (lanes/P4/moi_0612/BAO_D1S.md). CHAY TRONG CAY VA_i8du (job chep file vao cay, cd qua mt.sh).
Chong H6 hien hanh (h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft, FT_TAG _w6b2m3 -> h6w6b2m3_<s>) KHONG co bo gop hoc: logit dinh + 1 * TB z theo fold cua cac
thanh vien. D1S giu nguyen cong thuc do (he so 1 co dinh = OFFSET) va them MOT so hang hoi quy logistic hoc tren 9 dac trung moi cua dinh ung vien
(nhan = lab_x yx cua bang H6, nhu thanh vien X1), long theo fold nguoi noi, rieng vi / en (nhu H6); so hang can = 0 tai trung vi ung vien tep that
cac fold khac (quy uoc z_theo_fold cua H6). Khong dac trung moi -> so hang = 0 -> dung h6w6b2m3_<s>.
  kiem          -> tai lap h6w6b2m3_<s> bang ma nay (max |d|), khong ghi gi
  dung          -> kiem (dung neu lech) roi oof/h6w6b2m3d1_<s>.pkl
  a1r --s S     -> A1R hoc lai tren gt_p4_w6b2m3d1_<S>_ns005 + gmh.do GOC / A1R -> cache/n1126_gmh/d1s/
  giai_phau     -> cache/n1206_d1s/giai_phau.json + bang: DU, MULCQG_DU, D1S (A2X + A1R, vi (b) khong VSS)
  bao           -> bang thuoc cuoi + cong G1-G4 (dat truoc)"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
os.environ.setdefault("FT_CD", os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8")); os.environ.setdefault("FT_TAG", "_w6b2m3")
sys.path[:0] = [KHO, os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec"), os.path.join(KHO, "experts", "P4", "n1116", "vong_1118")]
import h6ft8 as H  # noqa: E402
import cuc_bo as CB  # noqa: E402

CB.MU = True
C, X0 = H.C, H.X0
S3, DT, W0, LAM = CB.SEEDS, C.DT, int(0.5 / C.DT), 1.0     # LAM = phat L2 (dac trung chuan hoa), DAT TRUOC, khong quet
VIM, ENM = ("a2z", "x1x", "x1g", "ft"), "ft"
TAG, GMD, NHAN = "d1", "d1s", "D1S"                          # ban phu D1P (d1p.py) doi ca bo ten nay
NEN, MQG, RA = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", f"gt_p4_w6b2m3{TAG}_{{s}}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh"); CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_d1s")
TEN = ["zmax", "z_mp3_48k", "z_mp3_44k", "z_aac_44k", "z_aac_48k", "co_z", "ghep_max", "ghep_tru_nguong", "kc_dinh_luoi"]
lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731  (nhu cuc_bo)


def nguong(s: str) -> dict:
    """{(lg, fold): nguong kenh ghep b0} thuoc cuoi @ 0,5 % tren bound nen DU = tep that cung ngon ngu cac fold KHAC (nhu luoi_du.nguong_ghep)."""
    from v6.boundary import fuse9 as F9, fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(NEN.format(s=s), NEN.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",))
    return ctx.th("b0", {i: ctx.mb[i][0] for i in ctx.real}, 0.005)


def dac_trung(tab, S, Z0, g, TH) -> np.ndarray:
    """9 cot / ung vien (TEN). z: +-0,5 s quanh t (nhu cuc_bo.z0_fold), 0 neu tep khong co z; ghep: fbgme3_<s> cot 0, max logit trong +-0,5 s;
    kc: s toi ung vien KHAC cung tep (|dt| > 2 khung = dung sai khop dinh cua cot1) co zmax > Z0 cua fold, chan tren 5 s."""
    X = np.zeros((len(tab["id"]), len(TEN))); X[:, 8] = 5.0; G = collections.defaultdict(list)
    for k, i in enumerate(tab["id"]):
        G[i].append(k)
    for i, ks in G.items():
        ks = np.array(ks); ts = tab["t"][ks]; f = int(tab["fold"][ks[0]])
        if i in S:
            for k, t in zip(ks, ts):
                X[k, 1:5] = [CB.zloc([h], t * DT - 0.5, t * DT + 0.5) for h in S[i]]; X[k, 0] = X[k, 1:5].max(); X[k, 5] = 1
            hi = ts[X[ks, 0] > Z0[f]]
            for k, t in zip(ks, ts):
                d = np.abs(hi - t); d = d[d > 2]
                if len(d):
                    X[k, 8] = min(5.0, d.min() * DT)
        gc = np.asarray(g[i], np.float32)[:, 0] if i in g else None
        for k, t in zip(ks, ts):
            w = gc[max(t - W0, 0):t + W0 + 1] if gc is not None else np.zeros(0)
            X[k, 6] = lg_(w.max()) if len(w) else lg_(0.0)
            X[k, 7] = X[k, 6] - lg_(TH[("vi" if tab["vi"][k] else "en", f)])
    return X


def hoc_lr(X, y, o, *_):
    """logistic: logit = o (offset, he so 1) + b + w.(X chuan hoa); phat L2 LAM tren w. -> ham du doan so hang moi, (b, w, mu, sd)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0; A = np.c_[np.ones(len(X)), (X - mu) / sd]; ys = 2.0 * y - 1

    def f(w):
        m = ys * (o + A @ w); gr = -A.T @ (ys * expit(-m)); gr[1:] += LAM * w[1:]
        return np.logaddexp(0, -m).sum() + 0.5 * LAM * (w[1:] ** 2).sum(), gr
    w = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
    return (lambda Xn: w[0] + ((Xn - mu) / sd) @ w[1:]), (w, mu, sd)


def h6(s, tab, SRC, key, F=None) -> tuple[dict, dict]:
    """= h6ft8.main voi --vi a2z,x1x,x1g,ft --en --enm ft --g 0 (khong --them / --nen) cho nen s; F (n ung vien) cong vao add / adde. -> (out, info)."""
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb")); dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
    gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32f3b_{s}.pkl"), "rb"))
    L = tab["vi"]; vids = set(tab["id"][L].tolist()); E = ~L; eids = set(tab["id"][E].tolist())
    pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & L & ~tab["vss"]
    Z = np.nanmean([X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in VIM], 0)
    pd_ = np.array([float(dep[i][t, 1]) if (i in dep and t < len(dep[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    ld = X0.lg(pd_); Ze = X0.z_theo_fold(SRC[ENM], ld, tab["real"] & (pd_ >= X0.SAN) & E, tab["fold"])
    F = np.zeros(len(Z)) if F is None else F
    add, ok, adde, oke = Z + F, ~np.isnan(Z), Ze + F, ~np.isnan(Ze)
    n = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0); ne = dict(n); out = {}
    for i, d in dep.items():
        P = np.asarray(d, np.float32)[:, :2].copy()
        if i in gh:
            G = np.asarray(gh[i], np.float32); m = min(len(P), len(G)); P[:m, 0] = G[:m, 0]
        if i in vids and i in v:
            c0 = np.asarray(v[i], np.float32)[:, 1].copy(); c = H.cot1(c0, X0.dinh(c0), i, key, add, ok, 0.0, n)
            m = min(len(P), len(c)); P[:m, 1] = c[:m]
        elif i in eids:
            c0 = P[:, 1].copy(); P[:, 1] = H.cot1(c0, X0.dinh(c0), i, key, adde, oke, 0.0, ne)
        out[i] = P
    return out, dict(n=n, ne=ne, off=np.where(L, lv + Z, ld + Ze), p=np.where(L, pv, pd_))


def nap():
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = H.nguon(tab)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    return tab, SRC, key


def kiem_s(s, tab, SRC, key) -> float:
    out, info = h6(s, tab, SRC, key); o = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb"))
    assert set(out) == set(o), "tap tep lech"
    d = max(float(np.abs(np.asarray(out[i], np.float16).astype(np.float32) - np.asarray(o[i], np.float32)).max()) for i in o)
    print(f"kiem tai lap h6w6b2m3_{s}: max |d| = {d:.3g} (vi {info['n']}, en {info['ne']})", flush=True)
    return d


def kiem(a) -> None:
    tab, SRC, key = nap()
    assert max(kiem_s(s, tab, SRC, key) for s in S3) == 0.0, "KHONG tai lap duoc h6w6b2m3 -> dung"


def dung(a) -> None:
    from sklearn.metrics import roc_auc_score
    tab, SRC, key = nap(); S, U = CB.nap_luoi(), CB.ung(); Z0 = CB.z0_fold(S, U, 0.99); print(f"Z0 theo fold: {Z0}", flush=True)
    y = np.load(os.path.join(X0.CD, "x1", "lab_x.npz"))["yx"].astype(float); assert len(y) == len(tab["id"])
    os.makedirs(CD, exist_ok=True); W = {}
    for s in S3:
        assert kiem_s(s, tab, SRC, key) == 0.0, f"KHONG tai lap duoc h6w6b2m3_{s} -> dung"
        _, info = h6(s, tab, SRC, key); o = info["off"]
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb")); X = dac_trung(tab, S, Z0, g, nguong(s)); F = np.zeros(len(o))
        for lg, L in (("vi", tab["vi"]), ("en", ~tab["vi"])):
            hoc = L & (info["p"] >= X0.SAN) & ~tab["vss"] & ~np.isnan(o)
            for f in range(5):
                tr = hoc & (tab["fold"] != f); du, w = hoc_lr(X[tr], y[tr], o[tr], tab["id"][tr], tab["real"][tr])
                c = float(np.median(du(X[tr & tab["real"]])))     # can nhu z_theo_fold cua H6: so hang = 0 tai trung vi ung vien tep THAT cac fold khac
                te = L & (tab["fold"] == f); F[te] = du(X[te]) - c; W[(s, lg, f)] = (w, c)
                print(f"{s} {lg} fold {f}: hoc {int(tr.sum())} (+{int(y[tr].sum())}), can {c:+.3f}, b {w[0][0]:+.3f}, w (chuan hoa) "
                      + ", ".join(f"{t} {x:+.3f}" for t, x in zip(TEN, w[0][1:])), flush=True)
            m = hoc & ~np.isnan(F); au = lambda q: roc_auc_score(y[m], q[m])  # noqa: E731
            print(f"{s} {lg} (chi bao, OOF ung vien, khong chon gi): AUC offset {au(o):.4f} -> offset + so hang moi {au(o + F):.4f}; F TB {F[L].mean():+.3f}, sd {F[L].std():.3f}", flush=True)
        out, info = h6(s, tab, SRC, key, F)
        print(f"h6w6b2m3{TAG}_{s}: vi {info['n']}, en {info['ne']} -> {C.save_oof(f'h6w6b2m3{TAG}_{s}', out)}", flush=True)
        np.savez(os.path.join(CD, f"dt_{s}.npz"), X=X, F=F, off=o, y=y)
    pickle.dump(W, open(os.path.join(CD, "he_so.pkl"), "wb"))


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: RA.format(s=s); gmh.CD = os.path.join(GM, GMD)
    print("A1R ->", GH.hoc(RA.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def recs(bound: str) -> dict:
    """= a4t.recs: {id: record} thuoc cuoi (higher + tach xoa), giai ma A2X + A1R (pkl hoc lai tren chinh bound), vi (b) khong VSS."""
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = (); goc = KCD.ZA1_PKL
    KCD.ZA1_PKL = os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl")
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u(); KCD.ZA1_PKL = goc
    return {i: R[i] for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and str(ctx.items[i]["meta"].get("source")) != "vss"}


def giai_phau(a) -> None:
    """Moi nen x ban: moi xoa vi bat (hr_xoa / nr_xoa), dong xoa sai (khong trung moi xoa that): o mep (<= 0,5 s) thao tac ghep SOT / DA BAT
    (bat = co dong ghep cung tep seg_match) / cho khac, tren tep that; moc ghep trung (hr_ghep / nr_ghep), dong ghep fp. (nhu a4t dinh_gia (a) + giai_phau)"""
    from v6.natural import req_check as RC
    J = {}; it = C.items_nat()
    for s in S3:
        for nm, b in (("DU", NEN), ("MULCQG_DU", MQG), ("D1S", RA)):
            t = collections.Counter()
            for i, r in recs(b.format(s=s)).items():
                if RC.constraint_reasons(r) is not None:
                    continue
                c = RC.contrib(r); m = r["_m"]
                for k in ("hr_xoa", "nr_xoa", "tp_xoa", "fp_xoa", "hr_ghep", "nr_ghep", "fp_ghep"):
                    t[k] += c[k]
                ge = [e for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "ghep"]
                xe = [e for e in m.get("edits") or [] if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
                gr = [x for x in RC.live_rows(r) if RC.row_type(x) == "ghep" and RC.is_segment(x)]
                for x in RC.live_rows(r):
                    if RC.row_type(x) != "xoa" or not RC.is_segment(x) or any(RC.seg_match(e, x, "xoa") for e in xe):
                        continue
                    tx = (x["start"] + x["end"]) / 2; eg = [e for e in ge if min(abs(tx - e["start"]), abs(tx - e["end"])) <= 0.5]; t["xoa_sai"] += 1
                    t["xoa_sai_tep_that"] += bool(it[i]["real"])
                    if not eg:
                        t["xoa_sai_cho_khac"] += 1
                    elif any(RC.seg_match(e, y, "ghep") for e in eg for y in gr):
                        t["xoa_sai_mep_ghep_bat"] += 1
                    else:
                        t["xoa_sai_mep_ghep_sot"] += 1
            J[f"{s}|{nm}"] = dict(t); print(s, nm, dict(t), flush=True)
    os.makedirs(CD, exist_ok=True); json.dump(J, open(os.path.join(CD, "giai_phau.json"), "w"), indent=1)


def bao(a) -> None:
    R = {"DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "D1S": [json.load(open(os.path.join(GM, GMD, f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda nm, lg, k: float(np.mean([r[lg][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, lg, k: int(sum(r[lg][k] for r in R[nm]))  # noqa: E731
    L = ["## Thước cuối A2X + A1R (học lại trên bound của bản), TB 3 nền; vi = natvi (b) không VSS, en = naten", "",
         "| lg | chỉ số | DU | MULCQG_DU | D1S | Δ vs DU | Δ vs MULCQG | D1S theo nền |", "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {lg} | {k} | {m('DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('D1S', lg, k):.4f} | {m('D1S', lg, k) - m('DU', lg, k):+.4f} | "
                     f"{m('D1S', lg, k) - m('MULCQG_DU', lg, k):+.4f} | {' / '.join(f'{r[lg][k]:.3f}' for r in R['D1S'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {lg} | {k} (tổng 3 nền) | {sm('DU', lg, k)} | {sm('MULCQG_DU', lg, k)} | {sm('D1S', lg, k)} | {sm('D1S', lg, k) - sm('DU', lg, k):+d} | "
                     f"{sm('D1S', lg, k) - sm('MULCQG_DU', lg, k):+d} | {' / '.join(str(r[lg][k]) for r in R['D1S'])} |")
    vu = lambda nm, lg: sm(nm, lg, "vg") + sm(nm, lg, "v03")  # noqa: E731
    G = [("G1 tệp thật vi (vg + v03, tổng 3 nền) ≤ DU + 1 và en ≤ DU + 1", vu("D1S", "vi") <= vu("DU", "vi") + 1 and vu("D1S", "en") <= vu("DU", "en") + 1,
          f"vi {vu('DU', 'vi')} → {vu('D1S', 'vi')}; en {vu('DU', 'en')} → {vu('D1S', 'en')}"),
         ("G2 7b vi ≥ MULCQG_DU + 0,010", m("D1S", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") + 0.010,
          f"{m('MULCQG_DU', 'vi', '7b'):.4f} → {m('D1S', 'vi', '7b'):.4f} ({m('D1S', 'vi', '7b') - m('MULCQG_DU', 'vi', '7b'):+.4f})"),
         ("G3 7a vi và 10g vi ≥ DU − 0,005", all(m("D1S", "vi", k) >= m("DU", "vi", k) - 0.005 for k in ("7a", "10g")),
          "; ".join(f"{k} {m('DU', 'vi', k):.4f} → {m('D1S', 'vi', k):.4f}" for k in ("7a", "10g"))),
         ("G4 en 7a, 7b, 10g, 10x ≥ DU − 0,005", all(m("D1S", "en", k) >= m("DU", "en", k) - 0.005 for k in ("7a", "7b", "10g", "10x")),
          "; ".join(f"{k} {m('D1S', 'en', k) - m('DU', 'en', k):+.4f}" for k in ("7a", "7b", "10g", "10x")))]
    L += ["", "**Cổng nhận (đặt trước, BAO_D1S.md):**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, o, v in G]
    gp = os.path.join(CD, "giai_phau.json")
    if os.path.exists(gp):
        J = json.load(open(gp)); tb = lambda nm, k: np.mean([J[f"{s}|{nm}"].get(k, 0) for s in S3])  # noqa: E731
        L += ["", "## Giải phẫu (A2X + A1R, vi (b) không VSS), TB / nền", "", "| | DU | MULCQG_DU | D1S | theo nền (D1S) |", "|---|---|---|---|---|"]
        for k, ten in (("hr_xoa", "mối xoá vi bắt"), ("nr_xoa", "mối xoá vi tổng"), ("xoa_sai", "dòng xoá sai"), ("xoa_sai_mep_ghep_sot", "… ở mép ghép SÓT (≤ 0,5 s)"),
                       ("xoa_sai_mep_ghep_bat", "… ở mép ghép ĐÃ BẮT"), ("xoa_sai_cho_khac", "… chỗ khác"), ("xoa_sai_tep_that", "… trên tệp thật"), ("fp_xoa", "fp_xoa (contrib)"),
                       ("hr_ghep", "mốc ghép trúng"), ("nr_ghep", "mốc ghép tổng"), ("fp_ghep", "dòng ghép fp")):
            L.append(f"| {ten} | {tb('DU', k):.1f} | {tb('MULCQG_DU', k):.1f} | {tb('D1S', k):.1f} | {' / '.join(str(round(J[f'{s}|D1S'].get(k, 0))) for s in S3)} |")
        sach = m("D1S", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") - 0.005 and tb("MULCQG_DU", "xoa_sai") - tb("D1S", "xoa_sai") >= 30
        L += ["", f"Phụ (đặt trước): 7b vi ≥ MULCQG_DU − 0,005 và dòng xoá sai giảm ≥ 30 / nền so MULCQG_DU: {'ĐẠT' if sach else 'KHÔNG'} "
              f"({tb('MULCQG_DU', 'xoa_sai'):.1f} → {tb('D1S', 'xoa_sai'):.1f})"]
    L += ["", f"⇒ **D1S: {'QUA cả 4 cổng' if all(o for _, o, _ in G) else 'TRƯỢT'}**"]
    print("\n".join(L).replace("D1S", NHAN))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "dung", "a1r", "giai_phau", "bao"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"kiem": kiem, "dung": dung, "a1r": a1r, "giai_phau": giai_phau, "bao": bao}[a.cmd](a)
