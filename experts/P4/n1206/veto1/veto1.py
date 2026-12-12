# -*- coding: utf-8 -*-
"""06/12 VETO1 (lanes/P4/moi_0612/BAO_VETO1.md): luoi codec lam bang chung PHU DINH. Tep co luoi manh, luoi co mat CA HAI PHIA vung diem cao,
hai phia CUNG do lech luoi va khong co buoc nhay pha trong vung => am thanh lien mach o do => ha logit vung do V = 5. Khong hoc.
  trich --lg vi|en --shard j --nshard m [--dev cuda]  (GPU) -> cache/n1206_veto1/{lg}_s{j}of{m}.pkl
      moi tep (natvi / naten goc khong VSS, = ds(tat) cua A3K): moi gia thuyet (rate, Nq, hop, zg, z, zl, ol, W)
        z = z_cat (vi zc25 = luoi.z_cat, en th25 = aac.z_cat_thieu: nhu cache san pham n1206_luoimuk / n1206_luoimuke)
        zl[t], ol[t] = z luoi / do lech tot nhat cua CUA SO khung [t, t + W) (W = 1 s), u chuan hoa theo khung nhu z_cat, chi khung co tin
      tep THAT them 2 vet cat TU TAO: 'thang' (xoa 0,2-1,0 s, noi thang) va 'fade' (+ crossfade tuyen tinh 20-50 ms) -> cung thong ke tren tep da cat
  chon --lg L  (CPU, chi tep THAT + vet cat tu tao) -> cache/n1206_veto1/chon_{lg}.json: tham so theo fold (luoi tham so dat truoc, BAO_VETO1)
  v12 / dung / a1r / bao : xem tung ham"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)


class _Lazy:                                                       # aac / luoi chi can khi trich (cay VA_i8du khong co a3k/aac.py)
    def __init__(self, ten):
        self.ten = ten

    def __getattr__(self, k):
        for p in ("experts/P4/n1206/a3k", "experts/P4/n1205/luoi_codec"):
            sys.path.insert(0, os.path.join(KHO, p))
        return getattr(__import__(self.ten), k)


A, L = _Lazy("aac"), _Lazy("luoi")

CD = os.path.join(KHO, "experts/P4/cache/n1206_veto1")
HV = ("48000/576/sin", "44100/576/sin", "44100/1024/sin", "48000/1024/sin", "44100/1024/sk")    # = n1206_luoimuk (4 cu + sk)
HE = ("16000/512/kbd@128",)                                                                       # = n1206_luoimuke
WS = (0.25, 0.5, 1.0)                                                                             # cua so luoi cuc bo (s): moi phia dung cua so LON NHAT vua trong tep


def thong_ke(q: np.ndarray, rate: int, N: int, thieu: bool) -> tuple:
    """-> (zg, z f16 (n,), zl f16 (3, n), ol i16 (3, n), Ws): zl[k, t] / ol[k, t] = z luoi / do lech tot nhat cua cua so khung [t, t + Ws[k]) (WS giay)."""
    hop = N / rate; r = (A.z_cat_thieu if thieu else L.z_cat)(q, m=25); Nq, n = q.shape; Ws = [max(int(round(w / hop)), 3) for w in WS]
    zl = np.zeros((len(Ws), n), np.float16); ol = np.zeros((len(Ws), n), np.int16)
    if n > min(Ws) and Nq > 1:
        med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0); ok = mad > 1e-6; u = np.where(ok, (q - med) / (mad + 1e-6), 0.0)
        C = np.concatenate([np.zeros((Nq, 1)), np.cumsum(u, 1)], 1); V = np.concatenate([[0], np.cumsum(ok)])
        for k, W in enumerate(Ws):
            if n <= W:
                continue
            S = C[:, W:] - C[:, :-W]; nv = V[W:] - V[:-W]; o = S.argmax(0); zz = S[o, np.arange(S.shape[1])] / np.sqrt(np.maximum(nv, 1))
            zz[nv < W / 2] = 0.0; zl[k, :len(zz)] = zz; ol[k, :len(o)] = o
    return float(r["zg"]), r["z"].astype(np.float16), zl, ol, Ws


def tk_tep(x: np.ndarray, lg: str, dev: str) -> list:
    out, qs = [], {}
    for h in map(A.hgt, HV if lg == "vi" else HE):
        if h[2] == "sk" and (h[0], h[1], "sin") in qs:                                              # sk = max(sin, KBD): dung lai q sin
            q = np.maximum(qs[(h[0], h[1], "sin")], A.q_of(x, (h[0], h[1], "kbd", h[3], h[4]), dev))
        else:
            q = A.q_of(x, h, dev); qs[h[:3]] = q
        out.append((h[0], q.shape[0], h[1] / h[0]) + thong_ke(q, h[0], h[1], lg == "en"))
    return out


def cat(x: np.ndarray, typ: str, rng) -> tuple:
    """vet cat tu tao (nhu A3K cat_tt): xoa dl 0,2-1,0 s bat dau trong [0,2; 0,6] do dai; 'fade' them crossfade 20-50 ms. -> (y, giay moi noi, dl giay)"""
    sr, n = 16000, len(x); s0 = int(rng.uniform(0.2, 0.6) * n); dl = min(int(rng.uniform(0.2, 1.0) * sr), max(n - s0 - sr, 0))
    lf = int(rng.uniform(0.02, 0.05) * sr) if typ == "fade" else 0
    if dl < int(0.1 * sr):
        return None, 0.0, 0.0
    if not lf:
        return np.concatenate([x[:s0], x[s0 + dl:]]), s0 / sr, dl / sr
    lf = min(lf, n - s0 - dl); r = np.linspace(0.0, 1.0, lf)
    return np.concatenate([x[:s0], x[s0:s0 + lf] * (1 - r) + x[s0 + dl:s0 + dl + lf] * r, x[s0 + dl + lf:]]), (s0 + lf / 2) / sr, dl / sr


def trich(a) -> None:
    import soundfile as sf
    os.makedirs(CD, exist_ok=True); D = A.ds(a.lg, True); out, t0, giay = {}, time.time(), 0.0
    for k, (i, w, s, kind, real) in enumerate(D):
        if k % a.nshard != a.shard or (a.gioi and len(out) >= a.gioi):
            continue
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; giay += len(x) / sr; r = {"h": tk_tep(x, a.lg, a.dev), "src": s, "real": real}
        if real:
            rng = np.random.default_rng(100003 + k); r["cut"] = {}
            for typ in ("thang", "fade"):
                y, j, dl = cat(x, typ, rng)
                if y is not None:
                    r["cut"][typ] = {"j": j, "dl": dl, "h": tk_tep(y, a.lg, a.dev)}; giay += len(y) / sr
        out[i] = r
        if len(out) % 100 == 0:
            print(f"  {len(out)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(CD, f"{a.lg}2_s{a.shard}of{a.nshard}{'_thu' if a.gioi else ''}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich {a.lg} {a.shard}/{a.nshard}: {len(out)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / max(giay, 1):.4f}) -> {p}", flush=True)


# ================================================================ luat phu quyet (khong hoc)
CAY = "/data/work/longvnm/local/VA_i8du"
OOF = os.path.join(CAY, "experts/P4/oof")
S3 = ("vft4v", "vft4vs1", "vft4vs2")
NEN, MQG, RA = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", "gt_p4_w6b2m3vt_{s}_ns005"
DT, SAN, V, LE = 0.02, 0.5, 5.0, 0.5          # khung cot diem, san vung diem cao, muc ha logit, le quanh vung (s)
LUOI = {"G": (5.0, 8.0, 12.0, 20.0), "Lc": (3.0, 4.0, 5.0, 6.0, 8.0), "Zv": (3.0, 4.0, 5.0, 6.0, 8.0), "tol": (0, 1)}   # DAT TRUOC (BAO_VETO1)
DELTA, HW = (-0.5, -0.25, 0.0, 0.25, 0.5), (0.0, 0.25, 0.75)     # vung gia quanh vet cat tu tao: [j + d - h, j + d + h] (phu quyet neu BAT KY vung nao)


def nap(lg: str) -> dict:
    import glob
    out = {}
    for p in sorted(glob.glob(os.path.join(CD, f"{lg}2_s*of3.pkl" if lg == "vi" else f"{lg}2_s0of1.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


def dac(hs: list, a_s: float, b_s: float) -> tuple:
    """thong ke cua vung [a_s, b_s] (giay) duoi gia thuyet THANG (zg lon nhat): (zg, min(zl trai, zl phai), lech do lech, z max trong [a - LE, b + LE]).
    Cua so trai ket thuc 2 khung truoc a - LE, phai bat dau 2 khung sau b + LE; moi phia dung cua so LON NHAT (WS) con nam trong tep; khong vua -> zl = -1."""
    rate, Nq, hop, zg, z, zl, ol, Ws = max(hs, key=lambda h: h[3]); n = len(z)
    eL = int(np.floor((a_s - LE) / hop)) - 2; sR = int(np.ceil((b_s + LE) / hop)) + 2
    z0, z1 = max(int((a_s - LE) / hop), 0), min(int((b_s + LE) / hop) + 1, n); zm = float(np.asarray(z[z0:z1], np.float32).max()) if z1 > z0 else 0.0
    kL = max((k for k, W in enumerate(Ws) if eL - W >= 0), default=None); kR = max((k for k, W in enumerate(Ws) if sR + W <= n), default=None)
    if kL is None or kR is None:
        return zg, -1.0, 9999, zm
    tl = eL - Ws[kL]; d = abs(int(ol[kL, tl]) - int(ol[kR, sR])) % Nq
    return zg, float(min(zl[kL, tl], zl[kR, sR])), min(d, Nq - d), zm


def phu(st: np.ndarray, P: tuple) -> np.ndarray:
    """st (k, 4) thong ke dac(); P = (G, Lc, Zv, tol) -> bool (k,)."""
    G, Lc, Zv, tol = P
    return (st[:, 0] >= G) & (st[:, 1] >= Lc) & (st[:, 2] <= tol) & (st[:, 3] < Zv)


def vung(p: np.ndarray) -> list:
    """vung diem cao = doan khung lien tiep co p >= SAN -> [(a, b) chi so khung, b gom]."""
    m = np.concatenate([[False], p >= SAN, [False]]).astype(np.int8); d = np.diff(m); a, b = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return list(zip(a.tolist(), b.tolist()))


def cot(lg: str, s: str, xoa: str | None = None) -> dict:
    """{kenh: {id: cot diem}} ma luat ap vao: ghep = fbgme3 cot 0; xoa = MULCQG_DU (vi) / nen h6w6b2m3 (en) cot 1 (xoa = ten OOF khac neu dua vao)."""
    xoa = xoa if xoa is not None else "h6w6b2m3" + ("mulcqg" if lg == "vi" else "")
    g = pickle.load(open(os.path.join(OOF, f"fbgme3_{s}.pkl"), "rb")); h = pickle.load(open(os.path.join(OOF, f"{xoa}_{s}.pkl"), "rb"))
    return {0: {i: np.asarray(v[:, 0], np.float32) for i, v in g.items()}, 1: {i: np.asarray(v[:, 1], np.float32) for i, v in h.items()}}


def fold_of() -> dict:
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    return {i: int(it["fold"]) for i, it in C.items_nat().items()}


def chon(a) -> None:
    """CHI tep THAT + vet cat tu tao. Fold k: trong luoi tham so, giu bo co ti le vet cat tu tao (fold khac) bi phu quyet <= 1 %; chon bo phu quyet
    VUNG CAO NHAT cua nhieu tep that (fold khac; moi kenh x 3 nen, vung dinh >= SAN) nhat; hoa -> it vet cat bi phu hon, G / Lc lon hon, Zv nho hon, tol nho hon."""
    X = nap(a.lg); FO = fold_of(); real = [i for i, r in X.items() if r["real"]]
    cut = [(FO[i], np.array([dac(c["h"], c["j"] + d - h, c["j"] + d + h) for d in DELTA for h in HW])) for i in real for c in X[i].get("cut", {}).values()]
    top = []                                                                   # (fold, thong ke vung cao nhat) moi tep that x kenh x nen
    for s in S3:
        K = cot(a.lg, s)
        for c in (0, 1):
            for i in real:
                p = K[c].get(i)
                if p is None or p.max() < SAN:
                    continue
                aa, bb = max(vung(p), key=lambda r: p[r[0]:r[1] + 1].max()); top.append((FO[i], dac(X[i]["h"], aa * DT, (bb + 1) * DT)))
    PS = list(itertools.product(*LUOI.values())); out = {"luoi": LUOI, "fold": {}, "bang": {}}
    CF = np.array([f for f, _ in cut]); CS = np.stack([st for _, st in cut]); TF = np.array([f for f, _ in top]); TS = np.array([st for _, st in top])
    PC = np.array([phu(CS.reshape(-1, 4), P).reshape(len(CS), -1).any(1) for P in PS]); PT = np.array([phu(TS, P) for P in PS])   # (bo, vet cat) / (bo, vung)
    for k in range(5):
        ck, tk = PC[:, CF != k], PT[:, TF != k]
        sc = [(int(tk[j].sum()), float(ck[j].mean()), P) for j, P in enumerate(PS)]
        ok = [x for x in sc if x[1] <= 0.01]
        best = max(ok, key=lambda x: (x[0], -x[1], x[2][0], x[2][1], -x[2][2], -x[2][3])) if ok else None
        out["fold"][k] = list(best[2]) if best else None
        out["bang"][k] = {"n_cut": int(ck.shape[1]), "n_top": int(tk.shape[1]), "chon": best[:2] if best else None, "cut_phu_min": float(ck.mean(1).min())}
        print(f"fold {k}: {len(ok)}/{len(PS)} bo qua rang buoc <= 1 %; chon {best}", flush=True)
    ra = {}                                                                    # ap tham so fold k vao tep that fold k (kiem, khong phai cong)
    for typ in ("thang", "fade"):
        v = [phu(np.array([dac(X[i]["cut"][typ]["h"], X[i]["cut"][typ]["j"] + d - h, X[i]["cut"][typ]["j"] + d + h) for d in DELTA for h in HW]), out["fold"][FO[i]]).any()
             for i in real if typ in X[i].get("cut", {}) and out["fold"][FO[i]]]
        ra[typ] = (int(np.sum(v)), len(v))
    t_ = [bool(phu(np.array([st]), out["fold"][f])[0]) for f, st in top if out["fold"][f]]
    out["ngoai_fold"] = {"cut": ra, "top_phu": (int(np.sum(t_)), len(t_))}
    zg = np.array([max(h[3] for h in X[i]["h"]) for i in real]); out["zg_that"] = {str(G): float(np.mean(zg >= G)) for G in LUOI["G"]}
    print(json.dumps(out["ngoai_fold"]), json.dumps(out["zg_that"]), flush=True)
    json.dump(out, open(os.path.join(CD, f"chon_{a.lg}.json"), "w"), indent=1, default=str)


def ghi(a) -> None:
    """CHAY TRONG CAY: thuoc cuoi A2X + A1R cua nen DU va MULCQG_DU -> moi tep vi (khong VSS) / en: lg, fold, that?, mb / argmax cot ghep / xoa,
    thao tac that [(loai, dau, cuoi, moc, [dong cung loai trung], kind)] (bo tep final 04 nhu cuc_bo.dem). Kiem 7b voi cuoi_A1R_<s>.json co san.
    -> cache/n1206_veto1_cay/rec_<du|mqg>_<s>.pkl"""
    from v6.boundary import fuse9 as F9, fusion as F
    from v6.natural import req_check as RC
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = ()
    ra = os.path.join(KHO, "experts/P4/cache/n1206_veto1_cay"); os.makedirs(ra, exist_ok=True); GM = os.path.join(KHO, "experts/P4/cache/n1126_gmh")
    for ten, b, ref in (("du", NEN, GM), ("mqg", MQG, os.path.join(GM, "mulcqg"))):
        for s in S3:
            bb = b.format(s=s); ctx = F9.Ctx9(bb, bb, "h2", F.NAT_SETS, drop_real_src=("vss",)); real = set(ctx.real)
            goc = KCD.ZA1_PKL; KCD.ZA1_PKL = os.path.join(KHO, "experts/P4/cache", f"giai_ma_hoc_{bb.replace('gt_p4_', '')}.pkl"); u = wx.giai_ma("A2X", KCD.Q2)
            try:
                rec = {r["id"]: r for r in ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0))}
            finally:
                u(); KCD.ZA1_PKL = goc
            src = {i: str(ctx.items[i]["meta"].get("source")) for i in rec}
            sets = {"vi": [i for i in rec if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in rec if ctx.items[i]["set"] == "v6naten"]}
            kt = json.load(open(os.path.join(ref, f"cuoi_A1R_{s}.json")))
            print(ten, s, "7b tinh lai / cuoi_A1R:", {lg: (round(float(KCD._chi([rec[i] for i in ids])["7b"]), 4), kt[lg]["7b"]) for lg, ids in sets.items()}, flush=True)
            out = {}
            for lg, ids in sets.items():
                for i in ids:
                    r = rec[i]; rr = [x for x in r["rows"] or [] if RC.is_segment(x)]; ed = []
                    if i not in real and r["final"] != "04":
                        for e in r["_m"].get("edits") or []:
                            t = RC.edit_type(e)
                            if RC.is_segment(e) and t in ("xoa", "ghep"):
                                m = [(float(x["start"]), float(x["end"])) for x in rr if RC.row_type(x) == t and RC.seg_match(e, x, t)]
                                ed.append((t, float(e["start"]), float(e["end"]), float(RC.joint_of(e)), m, str(r["kind"])))
                    out[i] = {"lg": lg, "fold": int(ctx.fold[i]), "real": i in real, "edits": ed, "mb": [float(v) for v in ctx.PB[i][:, :2].max(0)],
                              "am": [int(v) for v in ctx.PB[i][:, :2].argmax(0)]}
            p = os.path.join(ra, f"rec_{ten}_{s}.pkl"); pickle.dump(out, open(p, "wb")); print("->", p, flush=True); del ctx


def quyet(X: dict, P, ids, K: dict) -> dict:
    """{(kenh, id): [(a, b, phu?, thong ke)]} vung diem cao (khung) + quyet dinh phu quyet; P = {fold (str): bo | None}."""
    out = {}
    for c in (0, 1):
        for i, f in ids:
            p = K[c].get(i)
            if p is None:
                continue
            vs = vung(p); bo = P.get(str(f))
            if bo is None or i not in X or not vs:
                out[(c, i)] = [(x, y, False) for x, y in vs]; continue
            st = np.array([dac(X[i]["h"], x * DT, (y + 1) * DT) for x, y in vs]); ph = phu(st, tuple(bo))
            out[(c, i)] = [(x, y, bool(v), tuple(float(t) for t in s_)) for (x, y), v, s_ in zip(vs, ph, st)]
    return out


def doc_rec(ten: str, s: str, lg: str, IT: dict, K: dict) -> dict:
    """records BAC1 (on_dinh.ghi_rec, thuoc cuoi A2X + A1R) -> {id: lg, fold, that?, thao tac [(loai, dau, cuoi, moc, [dong cung loai trung], kind)], mb / am cot}.
    Bo tep final 04 khi dem moi (nhu cuc_bo.dem)."""
    from v6.natural import req_check as RC
    d = pickle.load(open(os.path.join(CAY, "experts/P4/cache/n1206_bac1", f"rec_{'nen' if ten == 'du' else 'mulcqg'}_{s}.pkl"), "rb")); out = {}
    for r in d[lg]:
        i = r["id"]; real = bool(IT[i]["real"]); rr = [x for x in r["rows"] or [] if RC.is_segment(x)]; ed = []
        if not real and r["final"] != "04":
            for e in r["_m"].get("edits") or []:
                t = RC.edit_type(e)
                if RC.is_segment(e) and t in ("xoa", "ghep"):
                    m = [(float(x["start"]), float(x["end"])) for x in rr if RC.row_type(x) == t and RC.seg_match(e, x, t)]
                    ed.append((t, float(e["start"]), float(e["end"]), float(RC.joint_of(e)), m, str(r["kind"])))
        out[i] = {"fold": int(IT[i]["fold"]), "real": real, "edits": ed, "mb": [float(K[c][i].max()) for c in (0, 1)], "am": [int(K[c][i].argmax()) for c in (0, 1)]}
    return out


def v12(a) -> None:
    """DINH GIA tren nhan that, DUNG MOT LAN cho tham so da khoa (chon_<lg>.json; BAO_VETO1 muc 3). Nen DU (cong) + MULCQG_DU (bao them, vi)."""
    L_ = [f"# VETO1 — định giá V1 / V2 trên nhãn thật (tự sinh `veto1.py v12`, {time.strftime('%d/%m %H:%M')})", "",
          "Nguồn mối: records thước cuối A2X + A1R của BAC1 (`VA_i8du/experts/P4/cache/n1206_bac1/rec_{nen,mulcqg}_<s>.pkl`; đã kiểm 7b / 10x vi, en khớp `cuoi_A1R_vft4v.json`, lệch 0).", ""]
    res = {}; IT = None
    for lg in ("vi", "en"):
        P = json.load(open(os.path.join(CD, f"chon_{lg}.json")))["fold"]; X = nap(lg); L_ += [f"## {lg} — tham số theo fold (G, Lc, Zv, tol): {P}", ""]
        for ten, xoa in (("du", "h6w6b2m3"), ("mqg", "h6w6b2m3mulcqg")):
            if lg == "en" and ten == "mqg":
                continue
            v1, v1s, v2, v2c, zt, zm_, nloi = [], [], [], {0: [], 1: []}, [], [], []
            for s in S3:
                if IT is None:
                    from experts.P4 import common as C
                    IT = C.items_nat()
                K = cot(lg, s, xoa); R = doc_rec(ten, s, lg, IT, K); ids = [(i, r["fold"]) for i, r in R.items()]
                Q = quyet(X, P, ids, K); nb = ns = nbp = nsp = 0
                for i, f in ids:
                    for t, st_, en_, j, m, kind in R[i]["edits"]:
                        c = 1 if t == "xoa" else 0; rg = Q.get((c, i), [])
                        if m:
                            dg = [v for v in rg if any(v[0] * DT <= e1 + DT and (v[1] + 1) * DT >= s1 - DT for s1, e1 in m)]
                            hit = any(v[2] for v in dg); nb += 1; nbp += hit; zm_ += [v[3][3] for v in dg if len(v) > 3]
                            if hit:
                                nloi.append((s, i, t, round(j, 2), kind))
                        else:
                            lo, hi = (j - 0.5, j + 0.5) if t == "xoa" else (st_ - 0.5, en_ + 0.5)
                            ns += 1; nsp += any(v[2] and v[0] * DT <= hi and (v[1] + 1) * DT >= lo for v in rg)
                v1.append(nbp / max(nb, 1)); v1s.append(nsp / max(ns, 1))
                real = [(i, f) for i, f in ids if R[i]["real"]]; pr = []
                for c in (0, 1):
                    for i, f in sorted(real, key=lambda x: -R[x[0]]["mb"][c])[:10]:
                        k = R[i]["am"][c]; rg = [v for v in Q.get((c, i), []) if v[0] <= k <= v[1]]; ok = bool(rg and rg[0][2]); pr.append(ok); v2c[c].append(ok)
                        tk = rg[0][3] if rg and len(rg[0]) > 3 else None
                        if tk:
                            zt.append(tk[3])
                        if s == "vft4v":
                            L_.append(f"- top10 kênh {'ghép' if c == 0 else 'xoá'} `{i}` (fold {f}, điểm {R[i]['mb'][c]:.4f}): "
                                      + (f"zg {tk[0]:.1f}, zl {tk[1]:.1f}, lệch {tk[2]:.0f}, z {tk[3]:.1f}" if tk else "không thống kê (không tham số / không cache)") + f" ⇒ {'PHỦ' if ok else 'giữ'}")
                v2.append(float(np.mean(pr)))
                L_.append(f"- {ten} {s}: mối đang bắt {nb}, bị phủ {nbp} ({nbp / max(nb, 1):.3f}); mối đang sót {ns}, bị phủ {nsp}; top10 bị phủ {int(np.sum(pr))}/{len(pr)}")
            g1, g2 = float(np.mean(v1)), float(np.mean(v2)); q = lambda v, x: f"{np.quantile(v, x):.2f}" if v else "nan"  # noqa: E731
            res[f"{lg}|{ten}"] = {"V1": g1, "V2": g2, "V1_qua": g1 <= 0.02, "V2_qua": g2 >= 0.40, "sot_phu": float(np.mean(v1s)), "V2_kenh": {c: float(np.mean(v)) for c, v in v2c.items()}}
            L_ += ["", f"**{lg} / nền {ten}: V1 = {g1:.4f} (≤ 0,02 {'ĐẠT' if g1 <= 0.02 else 'TRƯỢT'}); V2 = {g2:.3f} (≥ 0,40 {'ĐẠT' if g2 >= 0.40 else 'TRƯỢT'}); "
                   f"V2 theo kênh ghép / xoá {np.mean(v2c[0]):.3f} / {np.mean(v2c[1]):.3f}; mối đang sót bị phủ {np.mean(v1s):.4f}**", "",
                   f"z max quanh vùng cao nhất của tệp thật top10 (3 nền): trung vị {q(zt, .5)}, p90 {q(zt, .9)}, n {len(zt)}; quanh vùng của mối đang bắt: p10 {q(zm_, .1)}, trung vị {q(zm_, .5)}, n {len(zm_)}",
                   "", "Mối đang bắt bị phủ quyết: " + (", ".join(map(str, nloi[:40])) or "không có"), ""]
        rl = [i for i, r in X.items() if r["real"]]; zg = np.array([max(h[3] for h in X[i]["h"]) for i in rl])
        L_.append(f"Tệp thật {lg} có lưới mạnh: " + ", ".join(f"zg ≥ {G:g}: {int((zg >= G).sum())}/{len(zg)}" for G in LUOI["G"]) + "\n")
    print("\n".join(L_)); json.dump(res, open(os.path.join(CD, "v12.json"), "w"), indent=1)


def dung(a) -> None:
    """CHAY TRONG CAY: ap phu quyet (tham so theo fold, chon_<lg>.json) cho ngon ngu trong --lgs -> oof h6w6b2m3vt_<s> (tu MULCQG_DU; phan en = nen) + fbgme3vt_<s>."""
    from experts.P4 import common as C
    lgs = [x for x in a.lgs.split(",") if x]; X = {lg: nap(lg) for lg in lgs}; P = {lg: json.load(open(os.path.join(CD, f"chon_{lg}.json")))["fold"] for lg in lgs}
    FO = fold_of(); lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    for s in S3:
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb")); h = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb"))
        G2, H2, n = dict(g), dict(h), {}
        for lg in lgs:
            ids = [(i, FO[i]) for i in h if i in X[lg]]
            Q = quyet(X[lg], P[lg], ids, {0: {i: np.asarray(g[i][:, 0], np.float32) for i, _ in ids}, 1: {i: np.asarray(h[i][:, 1], np.float32) for i, _ in ids}})
            for (c, i), rg in Q.items():
                if not any(v[2] for v in rg):
                    continue
                src = G2 if c == 0 else H2; col = 0 if c == 0 else 1; sc = np.asarray(src[i], np.float32).copy()
                for v in rg:
                    if v[2]:
                        w = sc[v[0]:v[1] + 1, col]; sc[v[0]:v[1] + 1, col] = 1 / (1 + np.exp(-(lgt(w) - V))); n[f"{lg}|{c}"] = n.get(f"{lg}|{c}", 0) + 1
                src[i] = sc.astype(np.float16)
        print(s, "vung bi phu quyet (lg|kenh):", n, "->", C.save_oof(f"h6w6b2m3vt_{s}", H2), C.save_oof(f"fbgme3vt_{s}", G2), flush=True)


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: RA.format(s=s); gmh.CD = os.path.join(KHO, "experts/P4/cache/n1126_gmh", "vt")
    print("A1R ->", GH.hoc(RA.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def bao(a) -> None:
    """CHAY TRONG CAY: bang thuoc cuoi A2X + A1R (TB 3 nen) nen DU / MULCQG_DU / VT + cong G1-G3 (BAO_VETO1 muc 4)."""
    GM = os.path.join(KHO, "experts/P4/cache/n1126_gmh"); nj = lambda d: [json.load(open(os.path.join(d, f"cuoi_A1R_{s}.json"))) for s in S3]  # noqa: E731
    arms = {"nền DU": nj(GM), "MULCQG_DU": nj(os.path.join(GM, "mulcqg")), "VT": nj(os.path.join(GM, "vt"))}
    m = lambda arm, lg, k: float(np.mean([r[lg][k] for r in arms[arm]]))  # noqa: E731
    vu = lambda arm, lg: sum(r[lg]["vg"] + r[lg]["v03"] for r in arms[arm])  # noqa: E731
    L_ = ["Thước cuối A2X + A1R, TB 3 nền (cột cuối: VT theo nền vft4v / vft4vs1 / vft4vs2):", "", "| lg | chỉ số | nền DU | MULCQG_DU | VT | VT − nền DU | VT theo nền |", "|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L_.append(f"| {lg} | {k} | {m('nền DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('VT', lg, k):.4f} | {m('VT', lg, k) - m('nền DU', lg, k):+.4f} | "
                      + " / ".join(f"{r[lg][k]:.4f}" for r in arms["VT"]) + " |")
        for k in ("vg", "v03"):
            L_.append(f"| {lg} | {k} (tổng 3 nền) | {sum(r[lg][k] for r in arms['nền DU'])} | {sum(r[lg][k] for r in arms['MULCQG_DU'])} | {sum(r[lg][k] for r in arms['VT'])} | | |")
    g1 = {lg: vu("VT", lg) <= vu("nền DU", lg) + 1 for lg in ("vi", "en")}
    g2 = m("VT", "vi", "7b") >= 0.5340 + 0.015 or (m("VT", "en", "10x") >= 0.6324 and m("VT", "en", "7b") >= 0.6723)
    g3 = {(lg, k): m("VT", lg, k) >= m("nền DU", lg, k) - 0.005 for lg in ("vi", "en") for k in ("7a", "10g")}
    L_ += ["", "**Cổng nhận (đặt trước, BAO_VETO1 mục 4):**", "",
           "- G1 tệp thật bị báo (vg + v03, tổng 3 nền) ≤ nền DU + 1: " + "; ".join(f"{lg} {vu('VT', lg)} vs {vu('nền DU', lg)} {'ĐẠT' if g1[lg] else 'TRƯỢT'}" for lg in g1),
           f"- G2 7b vi {m('VT', 'vi', '7b'):.4f} ≥ 0,5490 HOẶC (10x en {m('VT', 'en', '10x'):.4f} ≥ 0,6324 VÀ 7b en {m('VT', 'en', '7b'):.4f} ≥ 0,6723): {'ĐẠT' if g2 else 'TRƯỢT'}",
           "- G3 7a / 10g ≥ nền DU − 0,005: " + "; ".join(f"{lg} {k} {m('VT', lg, k):.4f} vs {m('nền DU', lg, k):.4f} {'ĐẠT' if v else 'TRƯỢT'}" for (lg, k), v in g3.items()),
           "", f"⇒ **VT: {'QUA' if all(g1.values()) and g2 and all(g3.values()) else 'TRƯỢT'}**"]
    print("\n".join(L_))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--lg", default="vi"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--dev", default="cuda"); ap.add_argument("--gioi", type=int, default=0)
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--dem"); ap.add_argument("--lgs", default="vi,en")
    a = ap.parse_args(); globals()[a.cmd](a)
