# -*- coding: utf-8 -*-
"""k01_whisper (S7): ban CHEP cua experts/P4/cham_bo_moi.main (--p6-tron, khong --ft-dt / --them-hoc / acombo) + cot whisper cho verify.
Dung lai ham cua cham_bo_moi (dac trung 44 cot, hoc_fold, cham) — khong sua tep goc. Them:
  --wh none p8 p16 lr   cac bien the chay trong MOT process (dac trung tinh 1 lan):
        none = dung vft<base> (kiem tai lap);  pK = StandardScaler + PCA K tren vector wh.py (hoc tren ung vien vi fold != f);
        lr   = 1 cot logit probe (Scaler + PCA 32 + LR C 0,05 nhu h03b / h05x) theo kenh, hang hoc lay OOF trong (4 fold hoc), hang cham lay LR hoc du.
        Cot whisper chi co o ung vien tieng Viet (en = NaN); dau ra en THAY bang oof/v<base>(_<bo>).pkl -> en giu nguyen.
  --wh-kenh 01|0|1      0 = chi cot ghep lay ban whisper, cot xoa giu v<base> (ca vi); 1 = nguoc lai (chi xoa, ten _x)
  dac trung 44 cot luu / doc o cache/n1011_k01_whisper/feat_<base>_<bo>.pkl (lan 2 khong tinh lai).
  python -m experts.P4.n1011.k01_whisper.cham_wh --p6-tron ft4v --wh none p8 --cham-nat --bo [..] [--ban k01_whisper_ft4v]
      -> oof/<ban>_<bien the>.pkl (natvi / naten), oof/<ban>_<bien the>_<bo>.pkl ; MOPHONG_*.md vao cache/n1011_k01_whisper/
  python -m experts.P4.n1011.k01_whisper.cham_wh selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

from experts.P4 import cham_bo_moi as CB
from experts.P4 import common as C

CD = os.path.join(C.P4, "cache", "n1011_k01_whisper")


def gan_w(o: dict, Wc: dict | None) -> np.ndarray:
    """(n ung vien, 768) float32 theo thu tu (t, c) cua o; khong co trong cache -> NaN (ham thuan)."""
    out = np.full((len(o["t"]), 768), np.nan, np.float32)
    if Wc is not None:
        pos = {int(t): k for k, t in enumerate(Wc["t"])}
        for r, t in enumerate(o["t"]):
            k = pos.get(int(t))
            if k is not None:
                out[r] = Wc["W"][k]
    return out


def bien_doi(v: str, Wtr: np.ndarray, ytr: np.ndarray, ctr: np.ndarray, gtr: np.ndarray, Wte: np.ndarray, cte: np.ndarray) -> tuple:
    """cot whisper cho hang hoc (tr) / hang cham (te) cua mot fold; hang NaN giu NaN. v = pK | lr (ham thuan tren dau vao)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok_tr, ok_te = ~np.isnan(Wtr[:, 0]), ~np.isnan(Wte[:, 0])
    if v.startswith("p"):
        k = int(v[1:])
        m = make_pipeline(StandardScaler(), PCA(k, random_state=0)).fit(Wtr[ok_tr])
        A, B = np.full((len(Wtr), k), np.nan, np.float32), np.full((len(Wte), k), np.nan, np.float32)
        A[ok_tr] = m.transform(Wtr[ok_tr]); B[ok_te] = m.transform(Wte[ok_te]) if ok_te.any() else B[ok_te]
        return A, B
    assert v == "lr", v
    mk = lambda: make_pipeline(StandardScaler(), PCA(32, random_state=0), LogisticRegression(C=0.05, max_iter=3000))  # noqa: E731
    A, B = np.full((len(Wtr), 1), np.nan, np.float32), np.full((len(Wte), 1), np.nan, np.float32)
    for c in (0, 1):
        tr, te = ok_tr & (ctr == c), ok_te & (cte == c)
        for g in np.unique(gtr[tr]):                                      # OOF trong: 4 fold hoc
            a, b = tr & (gtr != g), tr & (gtr == g)
            A[b, 0] = mk().fit(Wtr[a], ytr[a]).decision_function(Wtr[b])
        if te.any():
            B[te, 0] = mk().fit(Wtr[tr], ytr[tr]).decision_function(Wte[te])
    return A, B


def noi(F: dict, ids: list, Wcol: np.ndarray) -> dict:
    """{id: o voi X noi them cot} cho ids theo thu tu hang da xep (ham thuan)."""
    out, r = {}, 0
    for i in ids:
        n = len(F[i]["t"])
        out[i] = {**F[i], "X": np.hstack([F[i]["X"], Wcol[r:r + n]])}; r += n
    return out


def khoi(F: dict, ids: list, WH: dict) -> tuple:
    W = np.vstack([WH[i] for i in ids]) if ids else np.zeros((0, 768), np.float32)
    y = np.concatenate([F[i]["y"] for i in ids]) if ids else np.zeros(0, np.int8)
    c = np.concatenate([F[i]["c"] for i in ids]) if ids else np.zeros(0, np.int8)
    return W, y, c


def nap_hoac(p: str, fn):
    if os.path.exists(p):
        print("doc cache", p, flush=True)
        return pickle.load(open(p, "rb"))
    v = fn()
    pickle.dump(v, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return v


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", nargs="*", default=[])
    ap.add_argument("--ban", default="")
    ap.add_argument("--cham-nat", dest="cham_nat", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mix-xoa", dest="mix_xoa", type=float, default=0.5)
    ap.add_argument("--p6-tron", dest="p6_tron", default="ft4v")
    ap.add_argument("--wh", nargs="*", default=["none", "p8"])
    ap.add_argument("--wh-kenh", dest="wh_kenh", default="01", choices=["01", "0", "1"])
    ap.add_argument("--lang", default="vi")
    a = ap.parse_args()
    base, ban = a.p6_tron, a.ban or f"k01_whisper_{a.p6_tron}"
    os.makedirs(CD, exist_ok=True)
    CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{base}.pkl"), "rb"))
    for b in a.bo:
        pb = os.path.join(C.OOF_DIR, f"fu_{base}_{b}.pkl")
        if os.path.exists(pb):
            CB.P6_OV[b] = pickle.load(open(pb, "rb"))
    items = C.items_nat()
    rid = []
    def ridges():
        if not rid:
            rid.append(CB.surprise_folds(items))
        return rid[0]
    Fc = nap_hoac(os.path.join(CD, f"feat_{base}_nat.pkl"), lambda: CB.dac_trung_nat(ridges(), a.jobs, CB.V.file_feats))
    bo = {}
    for b in a.bo:
        its, Fn = nap_hoac(os.path.join(CD, f"feat_{base}_{b}.pkl"), lambda: CB.dac_trung(b, ridges(), a.jobs, CB.V.file_feats)[:2])
        p6b = CB.p6_thay(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{b}.pkl"), "rb")), b)
        bo[b] = (its, Fn, p6b)
    print(f"natvi / naten: {len(Fc)} tep", flush=True)
    # vector whisper theo hang ung vien; chi tieng Viet
    lg_nat = {i: items[i]["meta"]["lang"] for i in Fc}
    Wn = pickle.load(open(os.path.join(CD, "wh_nat.pkl"), "rb"))
    WHn = {i: gan_w(Fc[i], Wn.get(i) if lg_nat[i] == a.lang else None) for i in Fc}
    WHb = {}
    for b, (its, Fn, _) in bo.items():
        pw = os.path.join(CD, f"wh_{b}.pkl")
        Wb = pickle.load(open(pw, "rb")) if os.path.exists(pw) else {}
        WHb[b] = {i: gan_w(Fn[i], Wb.get(i) if its[i]["meta"].get("lang") == a.lang else None) for i in Fn}
    for nm, F, WH, lg in [("nat", Fc, WHn, lg_nat)] + [(b, bo[b][1], WHb[b], {i: bo[b][0][i]["meta"].get("lang") for i in bo[b][1]}) for b in bo]:
        nv = sum(len(F[i]["t"]) for i in F if lg[i] == a.lang)
        thieu = sum(int(np.isnan(WH[i][:, 0]).sum()) for i in F if lg[i] == a.lang)
        print(f"  {nm}: ung vien {a.lang} {nv}, thieu vector whisper {thieu}", flush=True)
        assert thieu <= 0.005 * max(nv, 1), f"{nm}: thieu {thieu}/{nv} vector whisper — chay wh.py ext cho base {base}"
    ref = {"nat": pickle.load(open(os.path.join(C.OOF_DIR, f"v{base}.pkl"), "rb"))}
    for b in bo:
        ref[b] = pickle.load(open(os.path.join(C.OOF_DIR, f"v{base}_{b}.pkl"), "rb"))
    for v in a.wh:
        out_b, oof_nat = {b: {} for b in bo}, {}
        for f in range(5):
            tr = [i for i in Fc if items[i]["fold"] != f]
            te = [i for i in Fc if items[i]["fold"] == f]
            teb = {b: [i for i, it in its.items() if it["fold"] == f] for b, (its, _, _) in bo.items()}
            if v == "none":
                G, Gb = Fc, {b: bo[b][1] for b in bo}
            else:
                Wtr, ytr, ctr = khoi(Fc, tr, WHn)
                gtr = np.concatenate([np.full(len(Fc[i]["t"]), items[i]["fold"]) for i in tr])
                Wte = np.vstack([WHn[i] for i in te] + [WHb[b][i] for b in bo for i in teb[b]])
                cte = np.concatenate([Fc[i]["c"] for i in te] + [bo[b][1][i]["c"] for b in bo for i in teb[b]])
                A, B = bien_doi(v, Wtr, ytr, ctr, gtr, Wte, cte)
                G = {**noi(Fc, tr, A), **noi(Fc, te, B[:sum(len(Fc[i]["t"]) for i in te)])}
                r, Gb = sum(len(Fc[i]["t"]) for i in te), {}
                for b in bo:
                    n = sum(len(bo[b][1][i]["t"]) for i in teb[b])
                    Gb[b] = noi(bo[b][1], teb[b], B[r:r + n]); r += n
            mg, mx = CB.hoc_fold(G, items, f, {})
            if a.cham_nat:
                for i in te:
                    oof_nat[i] = CB.cham(G[i], mg, mx, a.mix_xoa)
            for b in bo:
                for i in teb[b]:
                    out_b[b][i] = CB.cham(Gb[b][i], mg, mx, a.mix_xoa).astype(np.float16)
            print(f"  {v} fold {f} xong", flush=True)
        def ghep_lai(o: dict, R: dict, lg: dict) -> dict:
            """en (va cot xoa khi --wh-kenh 0) lay tu v<base> -> en giu nguyen."""
            res = {}
            for i, s in o.items():
                s = np.asarray(s, np.float32).copy()
                if i not in R:
                    assert lg[i] == a.lang, f"{i} ({lg[i]}) khong co trong v{base} -> en khong giu nguyen duoc"
                    res[i] = s; continue
                r = np.asarray(R[i], np.float32)[:len(s)]
                if lg[i] != a.lang:
                    s[:len(r)] = r
                elif a.wh_kenh == "0":
                    s[:len(r), 1] = r[:, 1]
                elif a.wh_kenh == "1":                                   # chi cot xoa lay whisper (cho k05)
                    s[:len(r), 0] = r[:, 0]
                res[i] = s
            return res
        nm = f"{ban}_{v}" + ({"0": "_g", "1": "_x"}.get(a.wh_kenh, "") if v != "none" else "")
        if a.cham_nat:
            if v == "none":
                d = max(float(np.abs(np.asarray(oof_nat[i], np.float32) - np.asarray(ref["nat"][i], np.float32)[:len(oof_nat[i])]).max()) for i in oof_nat if i in ref["nat"])
                print(f"  kiem tai lap none vs v{base}: max |lech| = {d:.4g} tren {len(oof_nat)} tep", flush=True)
            C.save_oof(nm, ghep_lai(oof_nat, ref["nat"], lg_nat))
        for b, (its, _, p6) in bo.items():
            sc = ghep_lai(out_b[b], ref[b], {i: its[i]["meta"].get("lang") for i in its})
            C.save_oof(f"{nm}_{b}", sc)
            if b != "p4_dieukien" and a.cham_nat:
                dem, C.DEM = C.DEM, CD                                   # MOPHONG_*.md vao thu muc cua khoa, khong vao dem/
                try:
                    CB.bang_mophong(b, its, sc, p6, nm, nm)
                finally:
                    C.DEM = dem
        print(f"-> oof/{nm}.pkl (+ {len(bo)} bo)", flush=True)


def selftest() -> None:
    rng = np.random.default_rng(0)
    n = 400
    W = rng.normal(size=(n, 768)).astype(np.float32); y = (rng.random(n) < 0.3).astype(np.int8)
    W[y == 1, :5] += 2.0                                                  # tin hieu o 5 chieu dau
    W[:20] = np.nan                                                      # hang en / thieu
    c = rng.integers(0, 2, n).astype(np.int8); g = rng.integers(0, 4, n)
    A, B = bien_doi("p8", W[:300], y[:300], c[:300], g[:300], W[300:], c[300:])
    assert A.shape == (300, 8) and np.isnan(A[:20]).all() and np.isfinite(A[20:]).all() and np.isfinite(B).all()
    A, B = bien_doi("lr", W[:300], y[:300], c[:300], g[:300], W[300:], c[300:])
    from sklearn.metrics import roc_auc_score
    assert np.isnan(A[:20]).all() and roc_auc_score(y[20:300], A[20:, 0]) > 0.8 and roc_auc_score(y[300:], B[:, 0]) > 0.8
    o = {"t": np.array([3, 7, 9], np.int32)}
    w = gan_w(o, {"t": np.array([9, 3], np.int32), "W": np.stack([np.full(768, 9.0), np.full(768, 3.0)]).astype(np.float16)})
    assert w[0, 0] == 3 and np.isnan(w[1, 0]) and w[2, 0] == 9
    F = {"a": {"X": np.zeros((2, 3)), "t": np.zeros(2)}, "b": {"X": np.ones((1, 3)), "t": np.zeros(1)}}
    G = noi(F, ["a", "b"], np.arange(6, dtype=np.float32).reshape(3, 2))
    assert G["a"]["X"].shape == (2, 5) and G["b"]["X"][0, 3] == 4
    print("cham_wh selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
