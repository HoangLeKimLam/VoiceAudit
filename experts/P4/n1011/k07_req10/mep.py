# -*- coding: utf-8 -*-
"""k07_req10 (11/11) - BO CHON MEP dung DAC TRUNG MOI tai mep de cu (A1 / k07 da het thong tin trong ho so diem t5 c0 + fuse1 c4).
Moi de cu (a, b) cua dong ghep nhanh vung / rong / capdp / gan them, o MOI mep:
  wav hai phia : |ΔdB| va ΔdB (0,15 s), khoang cach pho log 16 bang da chuan muc (0,15 s, 0,4 s), Δ ti le nang luong > 4 kHz (0,15 s);
  whisper      : logit probe (Scaler + PCA32 + LR C 0,05, OOF person_fold) tren vector whisper-small L4 W06 (= k01 wh.vecs) tai khung mep.
Chon de cu theo P(hai mep <= 0,5 s) + IoU du doan A1; loc nhu A1 (khong chong dong 03 khac) + GIU KHUC 14 s cua trung diem (cap_rows) ->
dong / tep / vu oan y nguyen. Vector whisper: dung cache k01 (experts/P4/cache/n1011_k01_whisper/wh_nat.pkl), CHI tinh khung con thieu
bang `k01_whisper.wh them --out <cache k07>` (job GPU). Bien the: g (khong dac trung moi, cung bo loc) · w (+ wav) · ww (+ wav + whisper).
  python -m experts.P4.n1011.k07_req10.mep selftest
  python -m experts.P4.n1011.k07_req10.mep khung [--limit N]          -> ts.pkl, ts_moi.pkl (khung whisper con thieu), wav.pkl
  python -m experts.P4.n1011.k01_whisper.wh them --ts <cache k07>/ts_moi.pkl --out <cache k07> --dev cuda   (ma k01, chi khung thieu; job GPU)
  python -m experts.P4.n1011.k07_req10.mep probe  [--limit N]          -> wl.pkl
  python -m experts.P4.n1011.k07_req10.mep bao    [--limit N] --out <md> [--dat <tep>]   (tu hoc neu thieu mo hinh)
  python -m experts.P4.n1011.k07_req10.mep bao3   --out <md>           (3 dong duoi ww, qua run_serial.sh)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

from experts.P4 import common as C
from experts.P4 import giai_ma_hoc as GH
from experts.P4.n1011.k07_req10 import req10 as R

DT, SR, CHUNK = C.DT, 16000, 14.0
K01 = os.path.join(C.P4, "cache", "n1011_k01_whisper", "wh_nat.pkl")
NW = 5                                                   # so dac trung wav moi mep
BANDS = np.unique(np.geomspace(2, 257, 17).astype(int))  # bang log tren rfft 512 (31,25 Hz / bin)
VAR = ("g", "w", "ww")
_EX: dict = {}


def _sfx(limit: int) -> str:
    return "_lim" if limit else ""


def _fr(x: float) -> int:
    return int(round(x / DT))


def _pho(v: np.ndarray):
    """(log pho 16 bang da tru trung binh, ti le nang luong > 4 kHz) cua mot doan; None neu < 512 mau."""
    if len(v) < 512:
        return None
    n = (len(v) - 512) // 256 + 1
    F = np.stack([v[k * 256:k * 256 + 512] for k in range(n)]) * np.hanning(512)
    S = (np.abs(np.fft.rfft(F, axis=1)) ** 2).mean(0) + 1e-12
    b = np.log10(np.array([S[BANDS[j]:BANDS[j + 1]].sum() for j in range(len(BANDS) - 1)]))
    return b - b.mean(), np.log10(S[128:].sum() / S.sum())


def wav_dt(x: np.ndarray, e: float) -> list:
    """NW dac trung hai phia mep e (giay) cua wav x (16 kHz, mono); NaN khi cua so cham dau / cuoi tep."""
    s = int(e * SR)
    db = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-10)        # noqa: E731
    out = [np.nan] * NW
    L1, R1, L2, R2 = x[max(0, s - 2400):s], x[s:s + 2400], x[max(0, s - 6400):s], x[s:s + 6400]
    if len(L1) == 2400 and len(R1) == 2400:
        d = db(L1) - db(R1)
        out[0], out[1] = abs(d), d
        a, b = _pho(L1), _pho(R1)
        out[2], out[4] = float(np.linalg.norm(a[0] - b[0])), a[1] - b[1]
    if len(L2) == 6400 and len(R2) == 6400:
        out[3] = float(np.linalg.norm(_pho(L2)[0] - _pho(R2)[0]))
    return out


def _doc(p: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR, (p, sr)
    return x.mean(1) if x.ndim > 1 else x


def cands_of(ctx, i: str, t: list, base: tuple) -> list:
    """[(chi so dong trong decode, r0, x, nhanh, t, de cu)] cho dong ghep nhanh GATE cua tep i."""
    from v6.boundary import detect as D
    P = ctx.PB[i]
    dur, tg = len(P) * D.DT, ctx.t(t[0], i)
    out = []
    for n, r in enumerate(D.decode_file(P, (tg, ctx.t(t[1], i)), dur)):
        if r.get("via") != "ranh_gioi_ghep":
            continue
        x, br, tt = GH.nhanh(r, P, dur, tg, base)
        if br in GH.GATE:
            out.append((n, r, x, br, tt, GH.de_cu(P, None, x, r, br, tt, tg)))
    return out


# ---------------------------------------------------------------- khung (CPU)
def khung(bound: str, f03: float, limit: int) -> None:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    fr = defaultdict(set)
    for drop in ((), ("vss",)):                                  # nguong (a) / en va (b) vi khac nhau -> de cu khac nhau
        ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS, drop_real_src=drop)
        t = GH._thr(ctx, f03)
        ids = ctx.ids[::max(1, len(ctx.ids) // limit)][:limit] if limit else ctx.ids
        for i in ids:
            for *_, cs in cands_of(ctx, i, t, GH.BASE_V3):
                fr[i] |= {f for (a, b), _ in cs for f in (_fr(a), _fr(b))}
        del ctx
    it = C.items_nat()
    W, miss = {}, 0
    for i, fs in fr.items():
        w = (it.get(i) or {}).get("wav")
        if not w or not os.path.exists(w):
            miss += 1
            continue
        x, fs = _doc(w), np.array(sorted(fs), np.int32)
        W[i] = {"t": fs, "F": np.array([wav_dt(x, f * DT) for f in fs], np.float32)}
    k01 = pickle.load(open(K01, "rb"))
    moi = {i: sorted(set(map(int, fs)) - set(k01[i]["t"].tolist()) if i in k01 else set(map(int, fs))) for i, fs in fr.items() if i in W}
    os.makedirs(R.CACHE, exist_ok=True)
    sx = _sfx(limit)
    for name, obj in ((f"ts{sx}", {i: sorted(v) for i, v in fr.items()}), (f"ts_moi{sx}", {i: v for i, v in moi.items() if v}), (f"wav{sx}", W)):
        pickle.dump(obj, open(os.path.join(R.CACHE, name + ".pkl"), "wb"))
    nk = sum(len(v) for v in fr.values())
    print(f"khung: {len(fr)} tep, {nk} khung mep; thieu wav {miss} tep; whisper con thieu {sum(len(v) for v in moi.values())} khung "
          f"(k01 da co {nk - sum(len(v) for v in moi.values())})", flush=True)


# ---------------------------------------------------------------- probe whisper (CPU)
def probe(limit: int) -> None:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from v6.boundary import detect as D
    from experts.P4.do_dinh_vi import _edits03
    sx = _sfx(limit)
    ts = pickle.load(open(os.path.join(R.CACHE, f"ts{sx}.pkl"), "rb"))
    caches = [pickle.load(open(K01, "rb"))]
    p = os.path.join(R.CACHE, "smoke" if limit else "", "wh_nat.pkl")
    if os.path.exists(p):
        caches.append(pickle.load(open(p, "rb")))
    items = D.load_items()
    ids, fs, X, y, fo = [], [], [], [], []
    for i, want in ts.items():
        got = {}
        for c in caches:
            if i in c:
                got.update(zip(c[i]["t"].tolist(), c[i]["W"]))
        ed = [f for e, ty in _edits03({"_m": items[i]["meta"]}) if ty == "ghep" for f in (_fr(e["start"]), _fr(e["end"]))]
        for f in want:
            if f in got:
                ids.append(i); fs.append(f); X.append(got[f])
                y.append(bool(ed) and min(abs(f - g) for g in ed) <= 5); fo.append(items[i]["fold"])
    X, y, fo = np.asarray(X, np.float32), np.asarray(y), np.asarray(fo)
    lg = np.full(len(y), np.nan, np.float32)
    for k in range(5):
        m = make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.05, max_iter=2000))
        m.fit(X[fo != k], y[fo != k])
        lg[fo == k] = m.decision_function(X[fo == k])
    out = defaultdict(dict)
    for i, f, v in zip(ids, fs, lg):
        out[i][f] = float(v)
    pickle.dump(dict(out), open(os.path.join(R.CACHE, f"wl{sx}.pkl"), "wb"))
    from sklearn.metrics import roc_auc_score
    print(f"probe: {len(y)} khung co vector / {sum(len(v) for v in ts.values())}, duong {y.mean():.3f}, AUC OOF {roc_auc_score(y, lg):.3f}", flush=True)


# ---------------------------------------------------------------- dac trung them
def nap(limit: int) -> None:
    sx = _sfx(limit)
    W = pickle.load(open(os.path.join(R.CACHE, f"wav{sx}.pkl"), "rb"))
    _EX["wav"] = {i: dict(zip(v["t"].tolist(), v["F"])) for i, v in W.items()}
    p = os.path.join(R.CACHE, f"wl{sx}.pkl")
    _EX["wl"] = pickle.load(open(p, "rb")) if os.path.exists(p) else {}


def ex(i: str, a: float, b: float, v: str) -> list:
    if v == "g":
        return []
    nan = [np.nan] * NW
    w = _EX["wav"].get(i, {})
    out = list(w.get(_fr(a), nan)) + list(w.get(_fr(b), nan))
    if v == "ww":
        l = _EX["wl"].get(i, {})
        out += [l.get(_fr(a), np.nan), l.get(_fr(b), np.nan)]
    return out


def _X(cs: list, i: str, v: str) -> np.ndarray:
    B = np.nan_to_num(np.array([f for _, f in cs], np.float32), nan=-1)
    E = np.array([ex(i, a, b, v) for (a, b), _ in cs], np.float32).reshape(len(cs), -1)
    return np.hstack([B, E])


# ---------------------------------------------------------------- hoc
def hoc(bound: str, f03: float, limit: int) -> str:
    from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as Fu
    from experts.P4.do_dinh_vi import _edits03
    nap(limit)
    ctx = F9.Ctx9(bound, bound, "h2", Fu.NAT_SETS)
    t = GH._thr(ctx, f03)
    ids = [i for i in ctx.ids if any(ty == "ghep" for _, ty in _edits03({"_m": ctx.items[i]["meta"]}))]
    if limit:
        ids = ids[::max(1, len(ids) // limit)][:limit]
    M = {v: [] for v in VAR}
    yy, fo = [], []
    for i in ids:
        E = [(e["start"], e["end"]) for e, ty in _edits03({"_m": ctx.items[i]["meta"]}) if ty == "ghep"]
        for _, _, x, _, _, cs in cands_of(ctx, i, t, GH.BASE_V3):
            if max(GH._iou((x["start"], x["end"]), e) for e in E) <= 0:
                continue
            for v in VAR:
                M[v].append(_X(cs, i, v))
            yy += [any(max(abs(a - s), abs(b - e)) <= R.TOL for s, e in E) for (a, b), _ in cs]
            fo += [ctx.fold[i]] * len(cs)
    y, fo = np.array(yy), np.array(fo)
    rng = np.random.default_rng(7)
    ys = rng.permutation(y)
    out = {"bound": bound, "f03": f03, "n_de_cu": len(y), "models": {}}
    for v in VAR:
        X = np.vstack(M[v])
        fit = lambda m, t_=y: HGBC(**GH.HGB_KW).fit(X[m], t_[m])                    # noqa: E731
        md = {"gate": GH.GATE, "oof": {k: fit(fo != k) for k in range(5)}}
        if v == "ww":
            md["xao"] = {k: fit(fo != k, ys) for k in range(5)}
            md["full"] = fit(np.ones(len(y), bool))
        out["models"][v] = md
        print(f"hoc {v}: {X.shape} ti le duong {y.mean():.3f}", flush=True)
    p = os.path.join(R.CACHE, f"mep_{bound.replace('gt_p4_', '')}{_sfx(limit)}.pkl")
    pickle.dump(out, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)
    print("->", p)
    return p


# ---------------------------------------------------------------- patch
def _giu(c: tuple, v3: tuple, khac: list) -> bool:
    """De cu c duoc nhan: khong chong > 0,3 len dong khac ma v3 khong chong, VA trung diem cung khuc 14 s voi v3 (cap_rows khong doi)."""
    from v6.boundary.detect import _ov
    return int((c[0] + c[1]) / 2 // CHUNK) == int((v3[0] + v3[1]) / 2 // CHUNK) and all(_ov(c, o) <= 0.3 or _ov(v3, o) > 0.3 for o in khac)


def patch(Z: dict, ZA1: dict, v: str, che_do: str = "oof"):
    from v6.boundary import detect as D
    from v6.boundary import fuse9 as F9
    a1 = ZA1["models"]["khong_ft"]
    md = Z["models"][v]
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        if q not in self._r3:
            t = GH._thr(self, q)
            out = {}
            for i in self.ids:
                P = self.PB[i]
                dur, tg = len(P) * D.DT, self.t(t[0], i)
                r0s = D.decode_file(P, (tg, self.t(t[1], i)), dur)
                rows = [GH.nhanh(r, P, dur, tg, ZA1["base"])[0] if r.get("via") == "ranh_gioi_ghep" else r for r in r0s]
                k = self.fold[i]
                for n, _, x, _, _, cs in cands_of(self, i, t, ZA1["base"]):
                    khac = [(o["start"], o["end"]) for m, o in enumerate(rows) if m != n]
                    ok = [c for c in cs if _giu(c[0], cs[0][0], khac)]
                    X = _X(ok, i, v)
                    s = (md["full"] if che_do == "full" else md[che_do][k]).predict_proba(X)[:, 1]
                    s = s + (a1["full"] if che_do == "full" else a1["oof"][k]).predict(X[:, :len(ok[0][1])])
                    a, b = ok[int(np.argmax(s))][0]
                    rows[n] = {**x, "start": a, "end": b}
                for r in rows:
                    c = 0 if r["via"] == "ranh_gioi_ghep" else 1
                    r.update(kind="segment", nm=r["margin"] + self.t(t[c], i))
                out[i] = rows
            self._r3[q] = out
        return self._r3[q]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def _za1(bound: str) -> dict:
    return pickle.load(open(os.path.join(C.P4, "cache", f"giai_ma_hoc_{bound.replace('gt_p4_', '')}.pkl"), "rb"))


def bao(bound: str, f03: float, out_md: str, limit: int) -> bool:
    nap(limit)
    p = os.path.join(R.CACHE, f"mep_{bound.replace('gt_p4_', '')}{_sfx(limit)}.pkl")
    if not os.path.exists(p):
        hoc(bound, f03, limit)
    Z, ZA1 = pickle.load(open(p, "rb")), _za1(bound)
    modes = [("v3", lambda: GH.patch_v3()), ("A1 (khong_ft)", lambda: R.patch(None, ZA1)),
             ("k07m g (khong dac trung moi)", lambda: patch(Z, ZA1, "g")), ("k07m w (+wav)", lambda: patch(Z, ZA1, "w")),
             ("k07m ww (+wav+whisper)", lambda: patch(Z, ZA1, "ww")), ("k07m ww xao", lambda: patch(Z, ZA1, "ww", "xao"))]
    Rr = R.chay(bound, f03, limit, modes)
    L, dat = R.bang(bound, f03, Rr, [m for m, _ in modes], "k07m ww (+wav+whisper)", "k07m ww xao", limit, {})
    L[0] = L[0].replace("# N1011 K07 —", "# N1011 K07 bộ chọn mép (wav + whisper) —")
    L = [x for x in L if not x.startswith("### Trần") and x != "| ngôn ngữ · nhánh | dòng | đề cử v3 đạt Req 10 | CÓ đề cử đạt |" and x != "|---|---|---|---|"]
    txt = "\n".join(L) + "\n"
    old = open(out_md, encoding="utf-8").read() if os.path.exists(out_md) and not limit else ""
    open(out_md, "w", encoding="utf-8", newline="\n").write((old + "\n\n" if old else "") + txt)
    print(txt)
    print("->", out_md)
    return dat


def bao3(bound: str, f03: float, out_md: str) -> None:
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as B3e
    nap(0)
    Z, ZA1 = pickle.load(open(os.path.join(R.CACHE, f"mep_{bound.replace('gt_p4_', '')}.pkl"), "rb")), _za1(bound)
    tmp = os.path.join(R.CACHE, ".mep_bao3_tmp.md")
    L = ["", f"### 3 dòng — {bound} · k07m ww (+wav+whisper, oof) @ {f03:.2%}", ""]
    for mod in (B3, B3e):
        undo = patch(Z, ZA1, "ww")
        try:
            sys.argv = [mod.__name__, "--bound", bound, "--f03", str(f03), "--out", tmp]
            mod.main()
        finally:
            undo()
        L += [ln for ln in open(tmp, encoding="utf-8").read().splitlines() if ln.startswith("|")] + [""]
    os.remove(tmp)
    open(out_md, "a", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = np.r_[0.01 * rng.standard_normal(SR), 0.3 * rng.standard_normal(SR)].astype(np.float32)   # buoc muc +30 dB tai 1,0 s
    f = wav_dt(x, 1.0)
    assert abs(f[1] + 29.5) < 1.5 and f[0] > 28, f
    g = wav_dt(x, 0.5)
    assert abs(g[1]) < 1.0, g
    assert np.isnan(wav_dt(x, 0.05)[0]) and not np.isnan(wav_dt(x, 0.2)[0])
    assert _giu((10.0, 10.4), (10.1, 10.3), []) and not _giu((13.0, 15.4), (13.5, 13.9), [])
    assert not _giu((1.0, 2.0), (1.1, 1.3), [(1.5, 2.0)]) and _giu((1.0, 1.4), (1.1, 1.3), [(1.5, 2.0)])
    _EX.update(wav={"a": {50: np.arange(NW, dtype=np.float32)}}, wl={"a": {50: 2.5}})
    e = ex("a", 1.0, 3.0, "ww")
    assert len(e) == 2 * NW + 2 and e[:NW] == list(range(NW)) and np.isnan(e[NW]) and e[-2] == 2.5 and ex("a", 1.0, 3.0, "g") == []
    print("mep selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["khung", "probe", "hoc", "bao", "bao3", "selftest"])
    ap.add_argument("--bound", default="gt_p4_vft4v_ns004")
    ap.add_argument("--f03", type=float, default=0.004)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(C.DEM, "N1011_K07_REQ10.md"))
    ap.add_argument("--dat", default="")
    a = ap.parse_args()
    if a.buoc == "selftest":
        selftest()
    elif a.buoc == "khung":
        khung(a.bound, a.f03, a.limit)
    elif a.buoc == "probe":
        probe(a.limit)
    elif a.buoc == "hoc":
        hoc(a.bound, a.f03, a.limit)
    elif a.buoc == "bao3":
        bao3(a.bound, a.f03, a.out)
    else:
        ok = bao(a.bound, a.f03, a.out, a.limit)
        if a.dat:
            open(a.dat, "w").write("DAT\n" if ok else "KHONG\n")
