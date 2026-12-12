# -*- coding: utf-8 -*-
"""C2F (lanes/P4/moi_0612/BAO_C2F.md, 06/12): ngu dieu F0 qua moi xoa -> z_F0 tai dinh ung vien H6 vi; cong C1 = cot gop z_H6 + 1,0 x z_F0.
  bang             -> cache/n1206_c2f/hang.pkl (moi vi tri can dac trung: b1 / doi / nat / tam / u)
  trich --i I --n N-> dt_I.npy (13 dac trung cho hang I::N; F0 = Praat to_pitch_ac qua parselmouth, khong librosa.yin)
  do               -> markdown cong C1 + bang phu ra stdout
  selftest"""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_c2f"); B1 = os.path.join(KHO, "experts", "P4", "cache", "n1126_b1")
DU = "/data/work/longvnm/local/VA_i8du/experts/P4"
UNG = os.path.join(DU, "cache", "n1113_h6i8", "ung.pkl"); COT = os.path.join(DU, "oof", "h6w6b2m3_{s}.pkl")
NEN = ("vft4v", "vft4vs1", "vft4vs2")
SR, HW = 16000, 19200                                    # +-1,2 s
TEN = ("nL", "nR", "gap", "dnear", "adnear", "eL", "eR", "dslope", "dlevel", "dE", "dEall", "resL", "resR")
WT = {"b1": 1.0, "nat": 1.0, "doi": 2 / 3, "tam": 2 / 3, "u": 2 / 3}     # tong trong so moi nguon (chot truoc)


def bang(a) -> None:
    import json
    from experts.P4 import common as C
    from v6.natural import req_check as RC
    os.makedirs(CD, exist_ok=True)
    it = C.items_nat(keep=("edits", "level2", "lang", "source", "person", "speaker", "k1"))
    k1x = lambda i: ((it.get(i) or {}).get("meta", {}).get("k1") or {}).get("decision") in RC.CONSTRAINT_DEC
    O = set(pickle.load(open(COT.format(s=NEN[0]), "rb")))
    S = json.load(open(os.path.join(B1, "sinh.json"))); T = pickle.load(open(os.path.join(B1, "tam_b1.pkl"), "rb")); U = pickle.load(open(UNG, "rb"))
    R = []
    for r in S:
        if r["vi"]:
            R.append(dict(src="b1", y=1, wav=r["wav"], t=r["tc"], fold=r["fold"], id=r["id"]))
            R.append(dict(src="doi", y=0, wav=r["host_wav"], t=r["tc_host"], fold=r["fold"], id=r["host"]))
    for i, v in it.items():
        if v["set"] != "v6natvi" or str(v["meta"].get("source")) == "vss" or not v.get("wav"):
            continue
        for e in v["meta"].get("edits", []):
            if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                R.append(dict(src="nat", y=1, wav=v["wav"], t=RC.joint_of(e), fold=int(v["fold"]), id=i, fade=float(e.get("fade_ms") or 0),
                              ky=v["kind"].endswith("_ky"), goc=i in O, k1x=k1x(i)))
    m = (T["nhom"] != "e") & T["real"] & ~T["vss"] & (T["y"] == 0) & T["vi"]
    R += [dict(src="tam", y=0, wav=T["wav"][i], t=float(t), fold=int(f), id=i) for i, t, f in zip(T["id"][m], T["tc"][m], T["fold"][m]) if T["wav"].get(i)]
    for k in np.where(U["vi"] & ~U["vss"])[0]:
        i = U["id"][k]
        R.append(dict(src="u", y=0 if U["real"][k] else -1, wav=(it.get(i) or {}).get("wav") or U["wav"][i], t=(float(U["t"][k]) + 0.5) * 0.02,
                      fold=int(U["fold"][k]), id=i, real=bool(U["real"][k]), ui=int(k), k1x=k1x(i)))
    print(collections.Counter((r["src"], r["y"]) for r in R), flush=True)
    pickle.dump(R, open(os.path.join(CD, "hang.pkl"), "wb"))


def feat(x: np.ndarray) -> np.ndarray:
    """x: song float64 dai 2*HW, moc o giua -> 13 dac trung (TEN)."""
    import parselmouth
    p = parselmouth.Sound(x, SR).to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=400)
    ts = p.xs(); f = p.selected_array["frequency"]; tt = ts - HW / SR; v = f > 0
    st = np.where(v, 12 * np.log2(np.maximum(f, 1) / 100), np.nan)
    c = np.r_[0, np.cumsum(x * x)]; i = np.clip((ts * SR).astype(int), 200, len(x) - 200)
    e = 10 * np.log10((c[i + 200] - c[i - 200]) / 400 + 1e-10)
    L, R = v & (tt >= -1.0) & (tt <= -0.02), v & (tt >= 0.02) & (tt <= 1.0)
    Ln, Rn = L & (tt >= -0.3), R & (tt <= 0.3)
    b, af = np.where(v & (tt < 0) & (tt >= -1.0))[0], np.where(v & (tt > 0) & (tt <= 1.0))[0]
    gap = (tt[af[0]] if len(af) else 1.0) - (tt[b[-1]] if len(b) else -1.0)
    iL, iR = np.where(Ln)[0][-5:], np.where(Rn)[0][:5]
    mL = np.median(st[iL]) if len(iL) else np.nan; mR = np.median(st[iR]) if len(iR) else np.nan

    def fit(m):
        if m.sum() < 5:
            return np.nan, np.nan, np.nan
        a, c0 = np.polyfit(tt[m], st[m], 1); return a, c0, float(np.std(st[m] - (a * tt[m] + c0)))
    aL, bL, rL = fit(L); aR, bR, rR = fit(R)
    eL = mR - (aL * np.median(tt[iR]) + bL) if len(iR) else np.nan
    eR = mL - (aR * np.median(tt[iL]) + bR) if len(iL) else np.nan
    mean = lambda z: float(np.mean(z)) if len(z) else np.nan
    dlevel = mean(st[R]) - mean(st[L]); dE = mean(e[Rn]) - mean(e[Ln])
    dEall = mean(e[(tt > 0) & (tt <= 0.3)]) - mean(e[(tt < 0) & (tt >= -0.3)])
    return np.array([L.sum(), R.sum(), gap, mR - mL, abs(mR - mL), eL, eR, aR - aL, dlevel, dE, dEall, rL, rR], np.float32)


def _doc(wav: str, t: float) -> np.ndarray:
    c = int(round(t * SR)); a, b = c - HW, c + HW; n = sf.info(wav).frames
    x, sr = sf.read(wav, start=max(0, a), stop=min(n, b), dtype="float64", always_2d=True)
    assert sr == SR, (wav, sr)
    return np.pad(x[:, 0], (max(0, -a), max(0, b - n)))[:2 * HW]


def trich(a) -> None:
    R = pickle.load(open(os.path.join(CD, "hang.pkl"), "rb"))[a.i::a.n]; X = np.full((len(R), len(TEN)), np.nan, np.float32); loi = 0
    for k, r in enumerate(R):
        try:
            X[k] = feat(_doc(r["wav"], r["t"]))
        except Exception as ex:                                            # giu NaN, dem loi
            loi += 1; print("loi", r["src"], r["id"], repr(ex)[:120], flush=True)
        if k % 1000 == 0:
            print(f"{k}/{len(R)}", flush=True)
    p = os.path.join(CD, f"dt_{a.i}of{a.n}.npy"); np.save(p + ".tmp.npy", X); os.replace(p + ".tmp.npy", p)
    print(f"xong {len(R)} hang, loi {loi} -> {p}", flush=True)


def _mo(X, y, w):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=0).fit(X, y, sample_weight=w)


def _hoc(X, src, y, fold, bo: set):
    m = (y >= 0) & ~np.isin(fold, list(bo)); w = np.zeros(len(y))
    for s, tot in WT.items():
        g = m & (src == s)
        w[g] = tot / max(g.sum(), 1)
    return _mo(X[m], y[m], w[m])


def do(a) -> None:
    from experts.P4.n1111.q03_xoa_tvien.x0 import lg
    from experts.P4.n1206.c1w.c1w import auc, bat, nhom_fade
    R = pickle.load(open(os.path.join(CD, "hang.pkl"), "rb")); n = a.n; X = np.zeros((len(R), len(TEN)), np.float32)
    for i in range(n):
        X[i::n] = np.load(os.path.join(CD, f"dt_{i}of{n}.npy"))
    g = lambda c, d=None: np.array([r.get(c, d) for r in R])
    src, y, fold, ids, t = g("src"), g("y"), g("fold"), g("id"), g("t")
    real, k1x, goc, fade, ky = g("real", False), g("k1x", False), g("goc", False), g("fade", np.nan).astype(float), g("ky", False)
    # y = -1 o dinh u tren tep sua (khong hoc); dinh u tren tep that K1 04 khong vao hoc / hieu chuan / nguong
    y = np.where((src == "u") & k1x, -1, y)
    u, ur = src == "u", (src == "u") & real & ~k1x
    x502 = (src == "nat") & goc & ~k1x
    U = pickle.load(open(UNG, "rb")); ui = g("ui", -1)
    out = [f"## C2F — cổng C1 (5 fold, nền DU, TB 3 nền)", "",
           f"- Hàng: {dict(collections.Counter(zip(src.tolist(), y.tolist())))}; NaN theo cột: " + ", ".join(f"{c} {np.isnan(X[:, j]).mean():.2f}" for j, c in enumerate(TEN)),
           f"- Mối xoá vi bộ đo: {x502.sum()} (theo fold {dict(collections.Counter(fold[x502].tolist()))}); đỉnh ứng viên vi {u.sum()}, trên tệp thật (không K1 04) {ur.sum()}.", ""]
    zf = np.full(len(R), np.nan); cal = {}
    for k in range(5):
        M = _hoc(X, src, y, fold, {k}); s = (fold == k) & (u | x502); zf[s] = M.decision_function(X[s])
        ci = np.full(len(R), np.nan)
        for j in set(range(5)) - {k}:
            Mj = _hoc(X, src, y, fold, {k, j}); m = ur & (fold == j); ci[m] = Mj.decision_function(X[m])
        hc = ur & (fold != k); cal[k] = (hc, ci[hc].mean(), ci[hc].std())
        print(f"fold {k}: hieu chuan F0 {hc.sum()} dinh, TB {cal[k][1]:.3f} sd {cal[k][2]:.3f}", file=sys.stderr, flush=True)
    zF = np.full(len(R), np.nan)
    for k in range(5):
        m = fold == k; zF[m] = (zf[m] - cal[k][1]) / cal[k][2]
    np.save(os.path.join(CD, "zF.npy"), zF)
    fx = np.array([nhom_fade(f) if f == f else "" for f in fade])
    NH = ("0", "5", "20", "30–50")
    # bang phu: AUC z_F0 (khong phu thuoc nen)
    neg = ur
    out += ["### AUC z_F0: mối xoá vi bộ đo tại `joint` (dương) so với đỉnh ứng viên trên tệp thật vi (âm), gộp 5 fold (z theo fold)", "",
            "| nhóm | n mối | AUC z_F0 |", "|---|---|---|"]
    for name, m in [(f"fade {h}", x502 & (fx == h)) for h in NH] + [("fade ≥ 20", x502 & (fade >= 20)), ("kỹ", x502 & ky), ("tất cả", x502)]:
        out.append(f"| {name} | {m.sum()} | {auc(zF[m], zF[neg]):.4f} |")
    out += ["", "### Đặc trưng đơn lẻ (AUC thô, cùng cặp, ngoài cổng)", "", "| đặc trưng | AUC tất cả | AUC fade ≥ 20 |", "|---|---|---|"]
    for j, c in enumerate(TEN):
        q = np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j]))
        out.append(f"| {c} | {auc(q[x502], q[neg]):.4f} | {auc(q[x502 & (fade >= 20)], q[neg]):.4f} |")
    D = {}
    for s in NEN:
        O = pickle.load(open(COT.format(s=s), "rb"))
        c = np.array([float(np.asarray(O[i][int(U["t"][k]), 1], np.float32)) if (src[r] == "u" and i in O) else np.nan for r, (i, k) in enumerate(zip(ids, ui))])
        lc = lg(c); zH = np.full(len(R), np.nan)
        for k in range(5):
            hc = cal[k][0]; m = fold == k; zH[m] = (lc[m] - np.nanmean(lc[hc])) / np.nanstd(lc[hc])
        cols = {"hiện hành": np.nan_to_num(zH, nan=-99), "gộp": np.nan_to_num(zH, nan=-99) + 1.0 * zF, "chỉ z_F0": zF}
        res = {c_: [np.zeros(0, bool), 0, []] for c_ in cols}
        for k in range(5):
            ku, kx = u & (fold == k), x502 & (fold == k)
            dinh = list(zip(ids[ku], t[ku])); xoa = list(zip(ids[kx], t[kx])); that = set(ids[ur & (fold == k)].tolist())
            for c_, v in cols.items():
                thr, nt, b = bat(dinh, xoa, that, v[ku]); res[c_][0] = np.r_[res[c_][0], b]; res[c_][1] += nt; res[c_][2].append(round(float(thr), 3))
        D[s] = res
    xs = np.concatenate([np.where(x502 & (fold == k))[0] for k in range(5)])           # thu tu moi trong mang bat
    fk, kk = fx[xs], ky[xs]
    out += ["", "### Bắt mối xoá vi (ngưỡng mỗi fold = max-theo-tệp cao thứ 3 của tệp thật vi fold đó)", "",
            "| nền | cột | ngưỡng fold 0–4 | tệp thật ≥ ngưỡng (Σ 5 fold) | bắt / 502 | fade 0 | 5 | 20 | 30–50 | kỹ | chỉ cột này bắt (so hiện hành) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in NEN:
        base = D[s]["hiện hành"][0]
        for c_, (b, nt, thr) in D[s].items():
            out.append(f"| {s} | {c_} | {' / '.join(map(str, thr))} | {nt} | {b.sum()} | " + " | ".join(str(b[fk == h].sum()) for h in NH) + f" | {b[kk].sum()} | {(b & ~base).sum()} |")
    d = np.mean([D[s]["gộp"][0].sum() - D[s]["hiện hành"][0].sum() for s in NEN])
    out += ["", f"- **Cổng C1:** Δ (gộp − hiện hành), TB 3 nền = **{d:+.2f}** mối / 502 (theo nền: " +
            ", ".join(f"{s} {D[s]['gộp'][0].sum() - D[s]['hiện hành'][0].sum():+d}" for s in NEN) + f"); cần ≥ +40 ⇒ **{'QUA' if d >= 40 else 'TRƯỢT'}**", ""]
    print("\n".join(out))


def selftest() -> None:
    t = np.arange(2 * HW) / SR; f = np.where(t < HW / SR, 120.0, 120.0 * 2 ** (4 / 12))
    x = 0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.1 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    v = dict(zip(TEN, feat(x)))
    assert abs(v["dnear"] - 4) < 0.3 and v["gap"] < 0.1 and v["nL"] > 80 and abs(v["eL"] - 4) < 0.5, v
    print("selftest dat", {k: round(float(z), 3) for k, z in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bang", "trich", "do", "selftest"])
    ap.add_argument("--i", type=int, default=0); ap.add_argument("--n", type=int, default=2); a = ap.parse_args()
    {"bang": bang, "trich": trich, "do": do, "selftest": lambda a: selftest()}[a.cmd](a)
