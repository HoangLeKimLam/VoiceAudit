# -*- coding: utf-8 -*-
"""NHAT_KY 2.52 B (luật chốt trước): SNR / nền trên vector XLS-R gộp, dời mốc quyết định trên giá trị ước lượng (ngưỡng hợp đồng 10 dB giữ nguyên).
  X3 = Ridge hồi quy SNR (X2 của 2.51), chặn khi ước lượng < t · X4 = phân loại P(SNR < 10) như cond._oof, chặn khi điểm > t · X5 = X3 VÀ X4.
  Mốc hiệu chỉnh CHÉO theo fold: t của fold k chọn trên OOF của hai fold còn lại = mốc lỏng nhất có (a*) ≤ 2 %. CHỈ dev.

  .venv/Scripts/python.exe experts/P1/build_cond/thu_h1b_snr.py run | selftest
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl, pct  # noqa: E402
from cham_tram import cases_of  # noqa: E402

OUT = os.path.join(X.RES, "THU_H1B_SNR_2911.md")
A_MAX = 0.02
UV = {"X3": 0, "X4": 1, "X5": 2}


def diem_cls(m: dict, Xv: np.ndarray) -> np.ndarray:
    B = m["pca"].transform(m["sc"].transform(Xv))
    p = m["gb"].predict_proba(B)
    return (m["lr"].decision_function(B) / 3 + np.log(np.clip(p[:, 1], 1e-4, 1 - 1e-4) / np.clip(p[:, 0], 1e-4, 1)) / 2) / 2


def khop_cls(files: list, lab: dict, V: dict) -> dict:
    """Như cond._oof: chuẩn hoá → PCA 64 → LR (C 0,05) + HGB phân loại; lab: True = SNR < 10 dB."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xt, y = np.stack([V[f] for f in files]), np.array([int(lab[f]) for f in files])
    sc = StandardScaler().fit(Xt)
    pca = PCA(n_components=64, random_state=0).fit(sc.transform(Xt))
    A = pca.transform(sc.transform(Xt))
    return {"sc": sc, "pca": pca, "lr": LogisticRegression(C=0.05, max_iter=300, class_weight="balanced").fit(A, y),
            "gb": HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, class_weight="balanced", random_state=0).fit(A, y)}


def oof_cls(tr: list, ev: list, da: dict, V: dict) -> dict:
    lab = {f: da[f]["snr"] < 10 for f in tr}
    p = {}
    for k in (0, 1, 2):
        trk = [f for f in tr if fold(da[f]["base"]) != k and not da[f]["bien"]]
        tek = [f for f in ev if fold(da[f]["base"]) == k]
        m = khop_cls(trk, lab, V)
        p.update(zip(tek, diem_cls(m, np.stack([V[f] for f in tek])).tolist()))
    return p


def a_star(chan: dict, files: list, da: dict, share: dict) -> tuple:
    tom = H.bang_snr({"u": {f: chan[f] for f in files}}, {f: da[f] for f in files}, share)[1]["u"]
    return tom["a_star"], tom["ro"]


def moc(p: dict, files: list, da: dict, share: dict, thap: bool) -> float:
    """Mốc lỏng nhất có (a*) ≤ A_MAX trên files. thap=True: chặn khi p < t (t lớn = lỏng); False: chặn khi p > t (t nhỏ = lỏng)."""
    v = np.array([p[f] for f in files])
    grid = np.unique(np.quantile(v, np.linspace(0.0, 0.6, 121) if thap else np.linspace(0.4, 1.0, 121)))
    grid = grid[::-1] if thap else grid
    for t in grid:
        if a_star({f: (p[f] < t) if thap else (p[f] > t) for f in files}, files, da, share)[0] <= A_MAX:
            return float(t)
    return -np.inf if thap else np.inf


def cheo(p: dict, ev: list, da: dict, share: dict, thap: bool) -> tuple:
    """Quyết định trên ev với mốc của fold k chọn trên hai fold còn lại."""
    out, ts = {}, []
    for k in (0, 1, 2):
        pool = [f for f in ev if fold(da[f]["base"]) != k]
        t = moc(p, pool, da, share, thap)
        ts.append(round(t, 3))
        out.update({f: (p[f] < t) if thap else (p[f] > t) for f in ev if fold(da[f]["base"]) == k})
    return out, ts


class Quyet:
    """Bọc hàm quyết định thành .predict trả 0 dB (chặn) / 20 dB (nhận) để dùng lại thu_h1_xlsr.bao_v3 / bao_that (chặn khi < 10)."""
    def __init__(self, f):
        self.f = f

    def predict(self, Xm: np.ndarray) -> np.ndarray:
        return np.where(self.f(Xm), 0.0, 20.0)


def chon(tom: dict) -> str | None:
    ok = [u for u in UV if tom[u]["a_star"] <= A_MAX]
    if not ok:
        return None
    r = {u: tom[u]["ro"][0] / max(tom[u]["ro"][1], 1) for u in ok}
    best = max(r.values())
    return min((u for u in ok if r[u] >= best - 0.01), key=lambda u: UV[u])


def bao_kem(u: str, tr, ev, y, da, V, p3, p4, share, acc) -> list:
    m3 = X.lam("X2", tr, y, V)
    m4 = khop_cls([f for f in tr if not da[f]["bien"]], {f: da[f]["snr"] < 10 for f in tr}, V)
    T3, T4 = moc(p3, ev, da, share, True), moc(p4, ev, da, share, False)
    f3 = lambda Xm: m3.predict(Xm) < T3          # noqa: E731
    f4 = lambda Xm: diem_cls(m4, Xm) > T4        # noqa: E731
    f = {"X3": f3, "X4": f4, "X5": lambda Xm: f3(Xm) & f4(Xm)}[u]
    L = ["", f"- Báo kèm: {u} khớp trên cả train; mốc hiệu chỉnh trên toàn OOF v4 dev: X3 t = {T3:.2f} dB, X4 t = {T4:.3f}."]
    return L + X.bao_v3(Quyet(f), share) + X.bao_that(Quyet(f), acc)


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    da, V, tr, ev = X.du_lieu()
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    e0, e2 = X.e0_of(H.V4), X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0 and f in e2]
    y = {f: float(np.clip(da[f]["snr"], -10, 40)) for f in tr}
    base = {f: da[f]["base"] for f in tr}
    p3, p4 = X.oof("X2", tr, ev, y, V, base), oof_cls(tr, ev, da, V)
    d3, t3 = cheo(p3, ev, da, share, True)
    d4, t4 = cheo(p4, ev, da, share, False)
    res = {"X3": d3, "X4": d4, "X5": {f: d3[f] and d4[f] for f in ev}, "X2_10dB": {f: p3[f] < 10 for f in ev},
           "E0": {f: e0[f] for f in ev}, "E2": {f: e2[f] for f in ev}}
    Lb, tom = H.bang_snr(res, {f: da[f] for f in ev}, share)
    u = chon(tom)
    L = ["# SNR / nền: X3 / X4 / X5, mốc hiệu chỉnh chéo theo fold (NHAT_KY 2.52 B, luật chốt trước)", "",
         f"- Học v4 + v4b fold 0–2 ({len(tr)} tệp); chấm v4 dev ({len(ev)} tệp). Mốc theo fold: X3 t (dB) = {t3}; X4 t = {t4}.",
         "- X2_10dB = X2 của 2.51 (mốc 10 dB, đối chiếu). E0 = `cond.py`; E2 = mlp_F1 VÀ S2 (OOF).", ""] + Lb
    L += ["", f"- **Luật chọn ((a*) ≤ 2 %, bắt rõ cao nhất): {'chọn ' + u if u else 'không ứng viên nào đạt'}**"]
    if u:
        L += bao_kem(u, tr, ev, y, da, V, p3, p4, share, acc)
    L += ["", "- Chỉ dev. Muốn cài thì cần bộ test hàng ồn mới (v5 đã mở)."]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    rng = np.random.default_rng(0)
    dev_b = [b for b in (f"b{i}" for i in range(400)) if fold(b) <= 2][:60]
    files = [f"snr/x_{i}.wav" for i in range(1500)]
    s = rng.uniform(-5, 30, len(files))
    da = {f: {"snr": float(v), "is04": v < 10, "bien": False, "base": dev_b[i % 60]} for i, (f, v) in enumerate(zip(files, s))}
    share = {b: 0.25 for b in C.DAI}
    p = {f: da[f]["snr"] + rng.normal(0, 2) for f in files}
    t = moc(p, files, da, share, True)
    a, _ = a_star({f: p[f] < t for f in files}, files, da, share)
    assert a <= A_MAX and t < 10, (t, a)
    a2, _ = a_star({f: p[f] < t + 1.5 for f in files}, files, da, share)
    assert a2 > a, "mốc lỏng hơn phải chặn oan nhiều hơn"
    d, ts = cheo(p, files, da, share, True)
    assert set(d) == set(files) and len(ts) == 3
    assert chon({"X3": {"a_star": 0.01, "ro": (80, 100)}, "X4": {"a_star": 0.01, "ro": (80, 100)}, "X5": {"a_star": 0.03, "ro": (99, 100)}}) == "X3"
    print("thu_h1b_snr selftest dat · t =", round(t, 2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "selftest": selftest}[sys.argv[1]]()
