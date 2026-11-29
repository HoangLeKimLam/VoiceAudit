# -*- coding: utf-8 -*-
"""k05_xoa_vi (n1011): CHAM LAI ung vien XOA cua vft4v bang dac trung moi tai moc; cot GHEP giu nguyen (oof/v<nen>*.pkl cot 0).
Them vao 44 cot verify_v1, chi o hang kenh xoa (c == 1):
  wh : logit probe whisper-small L4 W06 (vector 768 cua k01_whisper/wh.py; chi vi, en = NaN): Scaler -> PCA 32 -> LR C 0,05 (h05x);
       hoc LONG NHAU: hang hoc lay OOF theo 4 fold hoc, hang cham lay LR hoc tren ca 4 fold.
  v  : lo chu V (h09, oof/lo_chu_v*.pkl, dB) max trong +-5 khung; tep thieu -> lo_chu_v.frame_scores tai cho.
Cot xoa = w logit(HGB) + (1 - w) logit(p6 cot 1) nhu cham_bo_moi.cham (vft4v: w 0,5). HGB nhu cham_bo_moi.hoc_fold.
Thuoc = Ctx9 nhu bao_3_dong dong (b) (vi, nguong khong VSS) / bao_3_dong_en dong (b1); chi thay cot 1 cua gt_p4_v<nen>_ns004.
  ext  [--bo nat p4_...]  (GPU) vector whisper con thieu so voi cache k01 -> cache/n1011_k05_xoa_vi/wh_<bo>.pkl
  cong                    (CPU) 2 nen (ft4v, ft4vs1 = 2 seed FT-4v) x 8 bien the; dai FPR 0,2-2 %; chia ngan sach ghep / xoa
                          -> dem/N1011_K05_XOA_VI.md + oof/k05_xoa_vi_<bien>_<nen>.pkl; DAT cong (dang ky truoc, ham dat_cong)
                          -> tu tao hang/cho/50_k05_xoa_vi_du.job ; ghi CD/cong.txt (DAT / TRUOT + ly do)
  du   --bo ...           (CPU) bien the chinh (nen ft4v) tren bo bao -> oof/k05_xoa_vi_whv50_ft4v_<bo>.pkl + MOPHONG vao out/
  kiem                    tai lap thuoc tren gt_p4_vft4v_ns004 (7b vi (b) 0,347)
  selftest
Bien moi truong: K05_CDIR (cache), K05_MD (bang), K05_LIM (so tep, chi smoke)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402

K = "k05_xoa_vi"
CD = os.environ.get("K05_CDIR") or os.path.join(C.P4, "cache", f"n1011_{K}")
K01 = os.path.join(C.P4, "cache", "n1011_k01_whisper")
OUTD = os.path.join(C.P4, "n1011", K, "out")
MD = os.environ.get("K05_MD") or os.path.join(C.DEM, "N1011_K05_XOA_VI.md")
NEN = {"ft4v": "vft4v", "ft4vs1": "vft4vs1"}                       # 2 seed cua FT-4v -> ban verify (cot ghep + bound gt_p4_<ban>_ns004)
TEN = ("base", "wh", "v", "whv")
BIEN = (("base", 0.5), ("wh", 0.5), ("v", 0.5), ("whv", 0.5), ("base", 0.75), ("whv", 0.75), ("base", 1.0), ("whv", 1.0))
CHINH, GOC = ("whv", 0.5), ("base", 0.5)                            # dang ky truoc: chi CHINH duoc mo chuoi 50_
QS = (0.002, 0.004, 0.0075, 0.01, 0.02)
CHIA = ((0.004, 0.004), (0.003, 0.005), (0.002, 0.006), (0.005, 0.003))   # (q ghep, q xoa)
RTF_WIN = 0.117                                                      # cpu-s / cua so whisper L4 (h03b: 0,035 cpu-s/s, 3 cua so / 10 s)
LIM = int(os.environ.get("K05_LIM", "0"))
NIT = 300                                                            # vong HGB (= hoc_fold); selftest ha xuong


def _lg(p):
    return CB._logit(p)


# ---------------------------------------------------------------- whisper (dung lai k01_whisper/wh.py)
def doc_wh(bo: str) -> dict:
    """{id: {t: vec f16}} gop cache k01 + cache k05."""
    out = {}
    for d in (K01, CD):
        p = os.path.join(d, f"wh_{bo}.pkl")
        if os.path.exists(p):
            for i, o in pickle.load(open(p, "rb")).items():
                out.setdefault(i, {}).update(zip(o["t"].tolist(), o["W"]))
    return out


def ext(bos: list) -> None:
    import torch
    from experts.P4.n1011.k01_whisper import wh as WH
    torch.set_num_threads(1)
    os.makedirs(CD, exist_ok=True)
    E = WH.Enc("cuda" if torch.cuda.is_available() else "cpu")
    for bo in bos:
        can = {}
        for b in NEN if bo == "nat" else ("ft4v",):                   # bo bao: chi nen ft4v (du chi cham nen nay)
            for i, (w, lg, ts) in WH.ung_vien(b, bo, "vi").items():
                can.setdefault(i, (w, set()))[1].update(ts)
        co = doc_wh(bo)
        can = {i: (w, {t for t in ts if t not in co.get(i, {})}) for i, (w, ts) in can.items()}
        can = {i: v for i, v in can.items() if v[1]}
        if LIM:
            can = dict(list(can.items())[:LIM])
        p = os.path.join(CD, f"wh_{bo}.pkl")
        cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
        t0 = time.time(); n = WH.tinh(E, cache, can); WH.luu(cache, p)
        print(f"ext {bo}: {len(can)} tep thieu, {n} vector moi (da co tu k01 / k05: {sum(len(v) for v in co.values())}), "
              f"{time.time() - t0:.0f}s -> {p}", flush=True)


# ---------------------------------------------------------------- dac trung them
def phu(F: dict, wh: dict, vd: dict, wavs: dict, lang: dict) -> dict:
    """{id: (W (n, 768) f32, v (n,))} theo thu tu ung vien cua F[id]; chi hang c == 1; wh chi khi lang vi; thieu -> NaN."""
    E = {}
    for i, o in F.items():
        n = len(o["t"]); W = np.full((n, 768), np.nan, np.float32); v = np.full(n, np.nan, np.float32)
        d = wh.get(i) if lang.get(i) == "vi" else None
        s = vd.get(i)
        if s is None and wavs.get(i):
            from experts.P4 import lo_chu_v as LV
            import soundfile as sf
            x = sf.read(wavs[i], dtype="float32")[0]
            s = LV.frame_scores(x.mean(1) if x.ndim > 1 else x, o["T"])
        for r, (t, c) in enumerate(zip(o["t"].tolist(), o["c"].tolist())):
            if c != 1:
                continue
            if d is not None and t in d:
                W[r] = d[t]
            if s is not None:
                v[r] = float(np.max(np.asarray(s[max(0, t - 5):t + 6], np.float32), initial=0.0))
        E[i] = (W, v)
    return E


def _probe():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.05, max_iter=3000))


def cot(ten: str, X: np.ndarray, pw: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.hstack([X] + ([pw[:, None]] if "wh" in ten else []) + ([v[:, None]] if ten.endswith("v") else []))


def hoc(F: dict, E: dict, fold: dict, f: int) -> dict:
    """mo hinh kenh xoa fold f (hoc tren tep fold != f): probe whisper + 4 HGB (TEN). HGB nhu cham_bo_moi.hoc_fold."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    tr = [i for i in F if fold[i] != f]
    m = [F[i]["c"] == 1 for i in tr]
    X = np.vstack([F[i]["X"][k] for i, k in zip(tr, m)]); y = np.concatenate([F[i]["y"][k] for i, k in zip(tr, m)])
    W = np.vstack([E[i][0][k] for i, k in zip(tr, m)]); v = np.concatenate([E[i][1][k] for i, k in zip(tr, m)])
    g = np.concatenate([np.full(int(k.sum()), fold[i]) for i, k in zip(tr, m)])
    ok = ~np.isnan(W[:, 0]); pw = np.full(len(y), np.nan, np.float32)
    co = ok.sum() > 50 and len(np.unique(y[ok])) == 2                # khong du vector whisper (chi smoke) -> bien the wh = khong wh
    md = {"probe": _probe().fit(W[ok], y[ok]) if co else None}
    for h in np.unique(g[ok]) if co else ():
        a, b = ok & (g != h), ok & (g == h)
        pw[b] = _probe().fit(W[a], y[a]).predict_proba(W[b])[:, 1]
    for ten in TEN:
        md[ten] = HGB(max_iter=NIT, learning_rate=0.06, random_state=0, class_weight="balanced").fit(cot(_eff(ten, md), X, _lg(pw), v), y)
    return md


def _eff(ten: str, md: dict) -> str:
    return ten if md["probe"] is not None else ten.replace("wh", "")


def diem(o: dict, e: tuple, md: dict) -> dict:
    """{ten: p HGB (n_xoa,)} + 'pw' (probe) cho hang c == 1 cua mot tep."""
    k = o["c"] == 1
    W, v = e[0][k], e[1][k]
    pw = np.full(int(k.sum()), np.nan, np.float32); ok = ~np.isnan(W[:, 0])
    if ok.any() and md["probe"] is not None:
        pw[ok] = md["probe"].predict_proba(W[ok])[:, 1]
    out = {"pw": pw}
    for ten in TEN:
        out[ten] = md[ten].predict_proba(cot(_eff(ten, md), o["X"][k], _lg(pw), v))[:, 1] if k.any() else np.zeros(0)
    return out


def khung(o: dict, p: np.ndarray, w: float) -> np.ndarray:
    """(T,) cot xoa nhu cham_bo_moi.cham: sigmoid(w logit p + (1 - w) logit p6 cot 1), ra_khung."""
    P = np.zeros((o["T"], 2), np.float32)
    k = o["c"] == 1
    if k.any():
        CB.ra_khung(o, 1 / (1 + np.exp(-(w * _lg(p) + (1 - w) * _lg(o["X"][k][:, 1])))), 1, P)
    return P[:, 1]


# ---------------------------------------------------------------- thuoc (Ctx9 nhu bao_3_dong / bao_3_dong_en)
class Thuoc:
    """Ctx9 cua bound gt_p4_<ban>_ns004; chi giai ma tep cua `bo` (v6natvi khong VSS cho (b) / v6naten cho (b1)); nguong tu moi tep that."""

    def __init__(self, bound: str, bo: str):
        from v6.boundary import fuse9 as F9
        from v6.boundary import fusion as FU
        self.vi = bo == "v6natvi"
        c = self.c = F9.Ctx9(bound, bound, "h2", FU.NAT_SETS, drop_real_src=("vss",) if self.vi else ())
        self.src = {i: str(c.items[i]["meta"].get("source")) for i in c.ids}
        c.ids = [i for i in c.ids if c.items[i]["set"] == bo and not (self.vi and self.src[i] == "vss")]
        self.goc = {i: c.PB[i][:, 1].copy() for i in set(c.ids) | set(c.real)}
        if LIM:
            c.ids = c.ids[:LIM]

    def dat(self, cols: dict) -> None:
        c = self.c
        for i, g in self.goc.items():
            v = g.copy(); n = cols.get(i)
            if n is not None:
                k = min(len(v), len(n)); v[:k] = np.asarray(n[:k], np.float16).astype(np.float32)
            c.PB[i][:, 1] = v
        c.mb = {i: c.PB[i][:, :2].max(0) for i in c.real}
        c._th.clear(); c._r3.clear()

    def do(self, q0: float, q1: float) -> dict:
        from v6.boundary import detect as D
        from v6.natural import req_check as RC
        c = self.c
        t = [c.th(f"b{k}", {i: c.mb[i][k] for i in c.real}, q) for k, q in ((0, q0), (1, q1))]
        rows = {}
        for i in c.ids:                                              # = Ctx9.rows03 nhung q rieng moi cot
            rr = D.decode_file(c.PB[i], (c.t(t[0], i), c.t(t[1], i)), len(c.PB[i]) * D.DT)
            for r in rr:
                k = 0 if r["via"] == "ranh_gioi_ghep" else 1
                r.update(kind="segment", nm=r["margin"] + c.t(t[k], i))
            rows[i] = rr
        key = ("k05", q0, q1); c._r3[key] = rows                     # ponytail: tiem vao cache rows03 cua Ctx9 (records chi dung f03 lam khoa)
        recs = c.records(key, 0.005, 0.0025, 0.0)
        c._r3.pop(key)
        m = RC.metrics(recs)
        that = [r for r in recs if r["expected"] == "01" and r["final"] != "04"]
        bao = [i for i, r in ((r["id"], r) for r in that) if {RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}]
        xl = sum(self.src[i] in ("edacc", "voxp") for i in bao)
        return {"7a": float(m.get("7a", np.nan)), "7b": float(m.get("7b", np.nan)), "fa": len(bao), "n": len(that), "fa_xl": xl}


# ---------------------------------------------------------------- cong
def nap_F(nen: str, items: dict, rid: list) -> dict:
    """dac trung 44 cot natvi / naten tren p6 --p6-tron nen: doc cache k01 (feat_<nen>_nat.pkl) hoac k05, khong thi tinh (n_jobs 1)."""
    if LIM:                                                          # smoke: cache fcombo (cung cau truc), khong tinh lai
        return dict(list(pickle.load(open(CB.V.CACHE, "rb")).items())[:LIM * 10])
    for d in (K01, CD):
        p = os.path.join(d, f"feat_{nen}_nat.pkl")
        if os.path.exists(p):
            print("doc", p, flush=True)
            return pickle.load(open(p, "rb"))
    CB.P6_OV.clear(); CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{nen}.pkl"), "rb"))
    if not rid:
        rid.append(CB.surprise_folds(items))
    F = CB.dac_trung_nat(rid[0], 1, CB.V.file_feats)
    p = os.path.join(CD, f"feat_{nen}_nat.pkl")
    pickle.dump(F, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return F


def chay(F: dict, E: dict, fold: dict) -> dict:
    """OOF {id: {ten: p, 'pw': p}} cho hang xoa."""
    out = {}
    for f in range(5):
        md = hoc(F, E, fold, f)
        for i in F:
            if fold[i] == f:
                out[i] = diem(F[i], E[i], md)
        print(f"  fold {f} xong", flush=True)
    return out


def auc_ung_vien(F: dict, S: dict, items: dict) -> dict:
    """AUC hang xoa vi: duong vs am tren TEP THAT (am dat nguong) — cho moi ten + probe."""
    from sklearn.metrics import roc_auc_score
    res = {}
    for ten in TEN + ("pw",):
        ys, ps = [], []
        for i, o in F.items():
            it = items[i]
            if it["meta"].get("lang") != "vi" or str(it["meta"].get("source")) == "vss":
                continue
            y = o["y"][o["c"] == 1]; p = S[i][ten]
            keep = (y == 1) | (it["real"] & (y == 0))
            ys.append(y[keep]); ps.append(p[keep])
        y, p = np.concatenate(ys), np.concatenate(ps); ok = ~np.isnan(p)
        res[ten] = (roc_auc_score(y[ok], p[ok]) if len(np.unique(y[ok])) == 2 else np.nan, int(y[ok].sum()), int((1 - y[ok]).sum()))
    return res


def dat_cong(R: dict) -> tuple[bool, str]:
    """CONG dang ky truoc 10/11 (CHINH whv w 0,5 vs GOC base w 0,5, cung nen, 2 nen):
    tb Δ7b vi (b) @0,4 % >= +0,02 va ca 2 nen > 0; tb Δ tren dai 0,2-2 % >= +0,015 va >= 7/10 o duong;
    vu oan (b) @0,4 % tang <= 1 moi nen; Δ7a vi >= -0,005 moi nen; tb Δ7b en (b1) >= -0,02 (ham thuan)."""
    d04 = [R[n][CHINH]["vi"][0.004]["7b"] - R[n][GOC]["vi"][0.004]["7b"] for n in R]
    dd = [R[n][CHINH]["vi"][q]["7b"] - R[n][GOC]["vi"][q]["7b"] for n in R for q in QS]
    dfa = [R[n][CHINH]["vi"][0.004]["fa"] - R[n][GOC]["vi"][0.004]["fa"] for n in R]
    d7a = [R[n][CHINH]["vi"][0.004]["7a"] - R[n][GOC]["vi"][0.004]["7a"] for n in R]
    den = [R[n][CHINH]["en"]["7b"] - R[n][GOC]["en"]["7b"] for n in R]
    dk = [("tb Δ7b@0,4 >= 0,02", np.mean(d04) >= 0.02), ("Δ7b@0,4 > 0 ca 2 nen", min(d04) > 0), ("tb Δ dai >= 0,015", np.mean(dd) >= 0.015),
          (">= 7/10 o dai duong", sum(x > 0 for x in dd) >= 7), ("vu oan +<= 1", max(dfa) <= 1), ("Δ7a >= -0,005", min(d7a) >= -0.005),
          ("tb Δ7b en >= -0,02", np.mean(den) >= -0.02)]
    s = (f"Δ7b@0,4 {['%+.3f' % x for x in d04]} · tb dai {np.mean(dd):+.3f} ({sum(x > 0 for x in dd)}/10 duong) · Δvu oan {dfa} · "
         f"Δ7a {['%+.3f' % x for x in d7a]} · Δ7b en {['%+.3f' % x for x in den]} · " + ", ".join(f"{a}: {'dat' if b else 'TRUOT'}" for a, b in dk))
    return all(b for _, b in dk), s


JOB50 = """# ETA: 90
# GPU: 1600
# k05_xoa_vi du (tu tao boi cong DAT): whisper bo bao -> bien the chinh whv w0,5 tren bo bao -> ghep_thu chinh thuc 2 seed + 3 dong + T4.5 -> N1011_K05_XOA_VI.md + CONTEXT
bash experts/P4/n1011/k05_xoa_vi/du.sh
"""


def cong() -> None:
    os.makedirs(CD, exist_ok=True)
    items = C.items_nat(); rid: list = []
    vd = pickle.load(open(os.path.join(C.OOF_DIR, "lo_chu_v.pkl"), "rb"))
    wh = doc_wh("nat")
    L = [f"# N1011 K05_XOA_VI — chấm lại kênh xoá (whisper L4 W06 + lỗ chữ V) trên vft4v, 2 seed FT-4v ({time.strftime('%d/%m %H:%M')}, tự ghi)", "",
         "Cột ghép giữ nguyên vft4v / vft4vs1. Thước = Ctx9 như bao_3_dong (b) (vi, ngưỡng không VSS) và bao_3_dong_en (b1) (en).",
         f"Biến thể: base = 44 cột (tái lập v<nen>); wh = + logit probe whisper (chỉ vi); v = + lỗ chữ V; whv = cả hai; w = trọng số logit HGB trong cột xoá. "
         f"Cổng đăng ký trước: {CHINH[0]} w {CHINH[1]} vs base w 0,5 (`k05.py dat_cong`).", ""]
    R, S_all = {}, {}
    for nen, ban in list(NEN.items())[:1 if LIM else None]:
        t0 = time.time()
        F = nap_F(nen, items, rid)
        fold = {i: items[i]["fold"] for i in F}
        E = phu(F, wh, vd, {i: items[i]["wav"] for i in F}, {i: items[i]["meta"].get("lang") for i in F})
        nvi = sum(int((F[i]["c"] == 1).sum()) for i in F if items[i]["meta"].get("lang") == "vi")
        thieu = sum(int(np.isnan(E[i][0][F[i]["c"] == 1, 0]).sum()) for i in F if items[i]["meta"].get("lang") == "vi")
        print(f"{nen}: {len(F)} tep, ung vien xoa vi {nvi}, thieu whisper {thieu}", flush=True)
        assert LIM or thieu <= 0.01 * nvi, f"thieu vector whisper {thieu}/{nvi} — chay k05.py ext"
        S = chay(F, E, fold); S_all[nen] = (F, S)
        ref = pickle.load(open(os.path.join(C.OOF_DIR, f"{ban}.pkl"), "rb"))
        cols = {b: {i: khung(F[i], S[i][b[0]], b[1]) for i in F} for b in BIEN}
        lech = max(float(np.abs(cols[GOC][i] - np.asarray(ref[i], np.float32)[:F[i]["T"], 1]).max()) for i in F if i in ref)
        au = auc_ung_vien(F, S, items)
        L += [f"## nền {nen} (cột ghép {ban}) — {len(F)} tệp, ứng viên xoá vi {nvi} (thiếu whisper {thieu}); tái lập base vs {ban}: max |lệch| cột xoá {lech:.3g}", "",
              "AUC ứng viên xoá vi (dương vs âm trên tệp thật): " + " · ".join(f"{k} {a:.3f}" for k, (a, _, _) in au.items())
              + f" (dương {au['base'][1]}, âm {au['base'][2]})", ""]
        tv, te = Thuoc(f"gt_p4_{ban}_ns004", "v6natvi"), Thuoc(f"gt_p4_{ban}_ns004", "v6naten")
        R[nen] = {}
        L += ["| biến thể | 7b vi (b) @0,2 / 0,4 / 0,75 / 1 / 2 % | 7a vi @0,4 | vu oan vi (b) @0,4 | 7b en (b1) @0,4 | 7a en | vu oan en thô / đã xử lý |",
              "|---|---|---|---|---|---|---|"]
        for b in BIEN:
            tv.dat(cols[b]); te.dat(cols[b])
            r = {"vi": {q: tv.do(q, q) for q in QS}, "en": te.do(0.004, 0.004)}
            R[nen][b] = r
            v4, e = r["vi"][0.004], r["en"]
            L.append(f"| {b[0]} w{b[1]} | " + " / ".join(f"{r['vi'][q]['7b']:.3f}" for q in QS) + f" | {v4['7a']:.3f} | {v4['fa']}/{v4['n']} | "
                     f"{e['7b']:.3f} | {e['7a']:.3f} | {e['fa'] - e['fa_xl']} / {e['fa_xl']} |")
            print(L[-1], f"({time.time() - t0:.0f}s)", flush=True)
        L += ["", f"Chia ngân sách kênh 03 giữa ghép / xoá (vi (b); hiện hành 0,4 / 0,4 %):", "",
              "| biến thể | q ghép / q xoá | 7a vi | 7b vi | vu oan vi (b) |", "|---|---|---|---|---|"]
        for b in (GOC, CHINH):
            tv.dat(cols[b])
            for q0, q1 in CHIA:
                r = tv.do(q0, q1)
                L.append(f"| {b[0]} w{b[1]} | {q0:.1%} / {q1:.1%} | {r['7a']:.3f} | {r['7b']:.3f} | {r['fa']}/{r['n']} |")
        that = [i for i in F if items[i]["real"] and items[i]["meta"].get("lang") == "vi"]
        rate = sum(int((F[i]["c"] == 1).sum()) for i in that) / max(sum(F[i]["T"] * C.DT for i in that), 1)
        L += ["", f"RTF ước (whisper chỉ ở ứng viên xoá vi): {rate:.3f} ứng viên/s trên tệp thật vi × {RTF_WIN} cpu-s = **{rate * RTF_WIN:.4f}** "
              f"(lỗ chữ V ≈ 0,007, h09)", ""]
        if not LIM:
            g = pickle.load(open(os.path.join(C.OOF_DIR, f"{ban}.pkl"), "rb"))
            for b in (GOC, CHINH):
                o = {}
                for i in F:
                    P = np.asarray(g[i], np.float32).copy(); P[:, 1] = cols[b][i][:len(P)]; o[i] = P
                C.save_oof(f"{K}_{b[0]}{int(b[1] * 100):02d}_{nen}", o)
        del tv, te
    ok, s = dat_cong(R)
    L += ["## Cổng", "", f"**{'ĐẠT' if ok else 'TRƯỢT'}** — {s}", ""]
    if ok and not LIM:
        p = os.path.join(C.DEM, "hang", "cho", f"50_{K}_du.job")
        open(p, "w").write(JOB50)
        L.append(f"→ đã tạo `{os.path.relpath(p, C.BASE)}`")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    open(os.path.join(CD, "cong.txt"), "w").write(("DAT " if ok else "TRUOT ") + s + "\n")
    print("\n".join(L[-4:]), "\n->", MD, flush=True)


# ---------------------------------------------------------------- du (sau khi cong DAT)
def du(bos: list) -> None:
    nen, ban = "ft4v", "vft4v"
    ten, w = CHINH
    items = C.items_nat(); rid = [CB.surprise_folds(items)]
    F = nap_F(nen, items, rid)
    fold = {i: items[i]["fold"] for i in F}
    E = phu(F, doc_wh("nat"), pickle.load(open(os.path.join(C.OOF_DIR, "lo_chu_v.pkl"), "rb")), {i: items[i]["wav"] for i in F},
            {i: items[i]["meta"].get("lang") for i in F})
    mds = [hoc(F, E, fold, f) for f in range(5)]
    arm_nat = f"{K}_{ten}{int(w * 100):02d}_{nen}"
    for bo in bos:
        CB.P6_OV.clear()
        pb = os.path.join(C.OOF_DIR, f"fu_{nen}_{bo}.pkl")
        if os.path.exists(pb):
            CB.P6_OV[bo] = pickle.load(open(pb, "rb"))
        its, Fn, p6 = CB.dac_trung(bo, rid[0], 1, CB.V.file_feats)
        pv = os.path.join(C.OOF_DIR, f"lo_chu_v_{bo}.pkl")
        En = phu(Fn, doc_wh(bo), pickle.load(open(pv, "rb")) if os.path.exists(pv) else {}, {i: its[i]["wav"] for i in Fn},
                 {i: its[i]["meta"].get("lang") for i in Fn})
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"{ban}_{bo}.pkl"), "rb"))
        out = {}
        for i, o in Fn.items():
            P = np.zeros((o["T"], 2), np.float32)
            if i in g:
                P[:, 0] = np.asarray(g[i], np.float32)[:o["T"], 0]
            P[:, 1] = khung(o, diem(o, En[i], mds[its[i]["fold"]])[ten], w)
            out[i] = P
        C.save_oof(f"{arm_nat}_{bo}", out)
        if bo != "p4_dieukien":
            os.makedirs(OUTD, exist_ok=True)
            dem, C.DEM = C.DEM, OUTD
            try:
                CB.bang_mophong(bo, its, out, p6, arm_nat, arm_nat)
            finally:
                C.DEM = dem
        print(f"du {bo}: {len(out)} tep -> oof/{arm_nat}_{bo}.pkl", flush=True)


def kiem() -> None:
    """tai lap thuoc: cot xoa nguyen cua gt_p4_vft4v_ns004 -> phai ra 7b vi (b) 0,347 / 7a 0,698 / vu oan 6/570 (FT4VS1.md), en (b1) 0,368."""
    for bo in ("v6natvi", "v6naten"):
        t0 = time.time(); th = Thuoc("gt_p4_vft4v_ns004", bo); t1 = time.time(); th.dat({}); r = th.do(0.004, 0.004)
        print(f"kiem {bo}: {r} (nap {t1 - t0:.0f}s, giai ma + cham {time.time() - t1:.0f}s, {len(th.c.ids)} tep)", flush=True)


# ---------------------------------------------------------------- selftest
def selftest() -> None:
    global NIT
    NIT = 15
    rng = np.random.default_rng(0)
    F, E, fold = {}, {}, {}
    for n in range(80):                                              # <= 255 hang hoc: HGB khong vao nhanh phan vi co trong so (cham)
        T, m = 200, 6
        c = np.array([0, 1] * (m // 2), np.int8); y = (rng.random(m) < 0.3).astype(np.int8)
        X = rng.normal(size=(m, 44)).astype(np.float32); X[:, 1] = rng.uniform(0.02, 0.98, m); X[:, 5] += 2 * y
        F[n] = {"X": X, "y": y, "c": c, "t": np.arange(10, 10 + 20 * m, 20).astype(np.int32), "T": T}
        fold[n] = n % 5
    vd = {n: np.where(rng.random(200) < 0.05, 20.0, 0.0).astype(np.float16) for n in F}
    wh = {n: {int(t): (rng.normal(size=768) + F[n]["y"][r]).astype(np.float16) for r, t in enumerate(F[n]["t"])} for n in F}
    lang = {n: "vi" if n % 2 else "en" for n in F}
    E = phu(F, wh, vd, {}, lang)
    W0, v0 = E[1]
    assert np.isnan(W0[F[1]["c"] == 0]).all() and not np.isnan(W0[F[1]["c"] == 1]).any() and np.isnan(E[0][0]).all()   # en -> NaN
    assert np.isnan(v0[F[1]["c"] == 0]).all() and v0[1] == float(vd[1][max(0, 30 - 5):36].astype(np.float32).max())
    S = chay(F, E, fold)
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([F[i]["y"][F[i]["c"] == 1] for i in F if lang[i] == "vi"]); pw = np.concatenate([S[i]["pw"] for i in F if lang[i] == "vi"])
    assert roc_auc_score(y, pw) > 0.8, roc_auc_score(y, pw)                                       # probe hoc duoc tin hieu gia
    # khung == cham_bo_moi.cham (cot xoa) voi HGB gia
    class M:
        def predict_proba(self, X): return np.tile([0.2, 0.8], (len(X), 1))
    o = F[1]
    ref = CB.cham(o, [M()], M(), 0.5)[:, 1]
    assert np.allclose(khung(o, np.full(int((o["c"] == 1).sum()), 0.8), 0.5), ref, atol=1e-6)
    R = {n: {b: {"vi": {q: {"7b": 0.30 + (0.05 if b == CHINH else 0), "7a": 0.7, "fa": 6} for q in QS}, "en": {"7b": 0.4}} for b in (GOC, CHINH)} for n in NEN}
    assert dat_cong(R)[0]
    R["ft4vs1"][CHINH]["vi"][0.004]["fa"] = 8
    assert not dat_cong(R)[0]
    print("k05 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["ext", "cong", "du", "kiem", "selftest"])
    ap.add_argument("--bo", nargs="*", default=["nat"])
    a = ap.parse_args()
    {"ext": lambda: ext(a.bo), "cong": cong, "du": lambda: du(a.bo), "kiem": kiem, "selftest": selftest}[a.buoc]()
