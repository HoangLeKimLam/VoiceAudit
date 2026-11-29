# -*- coding: utf-8 -*-
"""P4 (09/11, Pha A3, h02) - XU LOAI dong 03 ghep <-> xoa SAU NGUONG (chi en): moi dong le (mot dinh) da vuot nguong duoc gan lai loai theo
p(xoa | moi) cua mot HGB nho. KHONG them / bo dong -> tep bi bao, vu oan 03, Req 4 khong doi theo cau truc. Dong ghep CAP (hai mep) /
dong ghep da mo vung (v3) khong dung toi. Dac trung chi lay tu khung diem cua bound (6 cot) + nguong -> co san luc nop, khong can wav.
  python -m experts.P4.xu_loai hoc --bound gt_p4_t5        -> experts/P4/cache/xu_loai_gt_p4_t5.pkl (5 mo hinh fold, OOF theo person_fold)
  python -m experts.P4.xu_loai bao --bound gt_p4_t5 gt_p4_fcombo   -> experts/P4/dem/XU_LOAI.md (v1 / v3 / v3 + xu loai @ f03 0,004)
  python -m experts.P4.xu_loai selftest
Dung trong tien trinh khac: undo3 = giai_ma_v3.patch(**V3); undo = xu_loai.patch(pkl, langs=("en",)); ...; undo(); undo3()  (v3 truoc, xu loai sau)."""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C

DT = C.DT
# CAU HINH KHOA TRUOC (09/11, truoc khi chay bao): khong chinh sau khi thay so
V3 = dict(tau=0.15, cap=0.5, bam=0.2, gan=0.2, lech=False, rong=0.1, capho=None)      # giai ma v3 dang dung cho t5 (CONTEXT #60)
CFG = dict(q_hoc=0.02, tx=0.8, tg=0.2, langs=("en",), tol=0.5,
           hgb=dict(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, random_state=0))
ROW_HALF = 0.25


def dac(P: np.ndarray, t: int, tg: float, tx: float, en: bool) -> np.ndarray:
    """dac trung xu loai tai khung dinh t (ham thuan): diem 6 cot tai dinh / max +-3, ti so voi nguong, bang chung CAP (dinh ghep xa 0,3-5 s),
    cot 4 «doan ghep» hai phia 2 s, ngon ngu."""
    T, K = P.shape
    f = []
    for c in range(K):
        f += [P[t, c], P[max(0, t - 3):t + 4, c].max()]
    f += [P[t, 0] / tg, P[t, 1] / tx]
    far = np.r_[np.arange(max(0, t - 250), max(0, t - 15)), np.arange(min(T, t + 15), min(T, t + 251))]
    f += [P[far, 0].max() / tg if len(far) else 0.0, P[far, 1].max() / tx if len(far) else 0.0]
    pk, _ = find_peaks(P[:, 0].astype(float), height=0.5 * tg, distance=15)
    d = np.abs(pk - t); d = d[(d >= 15) & (d <= 250)]
    f += [float(len(d)), float(d.min() * DT) if len(d) else 9.0]
    c4L = float(P[max(0, t - 100):t, 4].mean()) if t > 0 and K > 4 else 0.0
    c4R = float(P[t + 1:t + 101, 4].mean()) if t + 1 < T and K > 4 else 0.0
    return np.array(f + [c4L, c4R, c4R - c4L, max(c4L, c4R), float(en)], np.float32)


def dinh_dong(r: dict, P: np.ndarray) -> tuple:
    """(kenh goc, khung dinh, dong le?) cua mot dong 03. Dong ghep le = rong <= 0,5 s va tam dong trung dinh (+-1 khung) -> khong phai cap / vung."""
    c = 0 if r.get("via") == "ranh_gioi_ghep" else 1
    a, b = int(r["start"] / DT), max(int(r["start"] / DT) + 1, int(np.ceil(r["end"] / DT)))
    a, b = max(0, min(a, len(P) - 1)), min(len(P), b)
    t = a + int(np.argmax(P[a:b, c]))
    le = c == 1 or ((r["end"] - r["start"]) <= 2 * ROW_HALF + 1e-6 and abs((r["start"] + r["end"]) / 2 - (t + 0.5) * DT) <= DT + 1e-6)
    return c, t, le


def doi_loai(r: dict, P: np.ndarray, dur: float, t: int, moi: int, tg: float, v3: dict | None) -> dict:
    """gan lai loai dong (ham thuan): xoa = dinh +-0,25 s; ghep = dinh +-0,25 s roi qua g3_ghep cua v3 (neu co)."""
    c = (t + 0.5) * DT
    out = {**r, "start": max(0.0, c - ROW_HALF), "end": min(dur, c + ROW_HALF), "via": "ranh_gioi_xoa" if moi else "ranh_gioi_ghep", "xu_loai": 1}
    if not moi and v3:
        from experts.P4.giai_ma_v3 import g3_ghep
        out = g3_ghep(out, P, dur, tg, **v3)
    return out


def nguong(ctx, q: float) -> list:
    return [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, q) for c in (0, 1)]


def hoc(bound: str) -> str:
    """hoc 5 mo hinh fold tren dong le cua natvi / naten o q_hoc (v3), nhan = loai moc that gan nhat (<= 0,5 s); dong khong gan moc bo qua."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from experts.P4 import giai_ma_v3 as G3
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    undo = G3.patch(**V3)
    try:
        ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS)
        r3 = ctx.rows03(CFG["q_hoc"]); th = nguong(ctx, CFG["q_hoc"])
        X, y, fo = [], [], []
        for i in ctx.ids:
            P = ctx.PB[i]; tg, tx = ctx.t(th[0], i), ctx.t(th[1], i)
            jg, jx = C.joints2(ctx.items[i]["meta"])
            for r in r3[i]:
                c, t, le = dinh_dong(r, P)
                if not le:
                    continue
                ct = (t + 0.5) * DT
                dg, dx = min([abs(ct - j) for j in jg] or [9]), min([abs(ct - j) for j in jx] or [9])
                if min(dg, dx) > CFG["tol"]:
                    continue
                X.append(dac(P, t, tg, tx, ctx.lang[i] == "en")); y.append(int(dx <= dg)); fo.append(ctx.fold[i])
    finally:
        undo()
    X, y, fo = np.array(X), np.array(y), np.array(fo)
    models = [H(**CFG["hgb"]).fit(X[fo != f], y[fo != f]) for f in range(5)]
    from sklearn.metrics import roc_auc_score
    oof = np.zeros(len(y))
    for f in range(5):
        oof[fo == f] = models[f].predict_proba(X[fo == f])[:, 1]
    en = X[:, -1] == 1
    info = {L: dict(n=int(m.sum()), xoa=int(y[m].sum()), auc=float(roc_auc_score(y[m], oof[m])), dung=float(((oof[m] > .5) == y[m]).mean()))
            for L, m in (("vi", ~en), ("en", en))}
    p = os.path.join(C.P4, "cache", f"xu_loai_{bound}.pkl")
    pickle.dump({"models": models, "cfg": CFG, "v3": V3, "bound": bound, "info": info}, open(p, "wb"))
    print(f"xu loai {bound}: {info} -> {p}", flush=True)
    return p


def patch(model_pkl: str, langs: tuple = ("en",), dem: dict | None = None):
    """boc Ctx9.rows03 HIEN TAI (v1 hoac v3 da patch): sau nguong, dong le cua tep thuoc `langs` duoc gan lai loai theo mo hinh fold cua nguoi noi
    (OOF). Khong them / bo dong. dem: dict dem so dong doi (ghep->xoa, xoa->ghep). Tra ham khoi phuc."""
    from v6.boundary import fuse9 as F9
    M = pickle.load(open(model_pkl, "rb"))
    cfg, v3 = M["cfg"], M["v3"]
    orig = F9.Ctx9.rows03
    dem = dem if dem is not None else {}

    def rows03(self, q: float) -> dict:
        done = self.__dict__.setdefault("_xl_done", set())
        out = orig(self, q)
        if q in done:
            return out
        th = nguong(self, q)
        for i in self.ids:
            if self.lang[i] not in langs:
                continue
            P = self.PB[i]; dur = len(P) * DT; tg, tx = self.t(th[0], i), self.t(th[1], i)
            new = []
            for r in out[i]:
                c, t, le = dinh_dong(r, P)
                if le:
                    p = M["models"][self.fold[i]].predict_proba(dac(P, t, tg, tx, self.lang[i] == "en")[None])[0, 1]
                    moi = 1 if p > cfg["tx"] else 0 if p < cfg["tg"] else c
                    if moi != c:
                        k = "ghep->xoa" if moi else "xoa->ghep"
                        dem[k] = dem.get(k, 0) + 1
                        r = doi_loai(r, P, dur, t, moi, tg, v3)
                new.append(r)
            out[i] = new
        done.add(q)
        return out
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def bao(bounds: list, q: float = 0.004) -> None:
    """v1 (P0) / v3 / v3 + xu loai tren moi bound @ f03 q: vi 3 dong (a / b / c), en (a = b1, vu oan tho / da xu ly), Req 10 / 11 tach kenh, theo fold."""
    import gc
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as BE
    from experts.P4 import giai_ma_v3 as G3
    from experts.P4.do_dinh_vi import contrib1011
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    g = lambda m, k: float("nan") if m.get(k) is None else float(m[k])                  # noqa: E731
    run = lambda c: c.records(q, 0.005, 0.0025, 0.0, fspl=0.0, snap=False, typed=False)   # noqa: E731
    pct = lambda t: f"{t[0]}/{t[1]} = {100 * t[0] / max(t[1], 1):.1f} %"                 # noqa: E731
    L = [f"# XU LOAI ghep <-> xoa sau nguong (chi en) — f03 {q:.2%}/kenh, freg 0,5 %, fh 0,25 %; cau hinh khoa truoc: {CFG}; v3 = {V3}", "",
         "Thuoc: bo cham chinh xac (Ctx9.records + req_check), vi dong (b) = nguong tren tep that khong VSS, en (b1) = nguong tren moi tep that en, "
         "vu oan tach tho / da xu ly (EDACC, VoxPopuli). Xu loai: mo hinh fold cua nguoi noi (OOF), chi doi dong le; khong them / bo dong.", ""]
    for bound in bounds:
        pkl = os.path.join(C.P4, "cache", f"xu_loai_{bound}.pkl")
        if not os.path.exists(pkl):
            hoc(bound)
        info = pickle.load(open(pkl, "rb"))["info"]
        ctxA = F9.Ctx9(bound, bound, "h2", F.NAT_SETS)
        ctxB = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
        src = {i: str(ctxA.items[i]["meta"].get("source")) for i in ctxA.ids}
        L += [f"## {bound}", "", f"Xu loai (OOF, dong le o q_hoc {CFG['q_hoc']}): {info}", "",
              "| ban | vi (a) vu oan | vi (b) vu oan | vi (b) Req4 | vi (b) 7a | vi (b) 7b | vi (b) Req10 ghep / xoa | vi (b) Req11 | "
              "en vu oan tho · da xu ly | en Req4 | en 7a | en 7b | en Req10 ghep / xoa | en Req11 | dong doi |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        fold_rows = []
        for ten in ("v1 (P0)", "v3", "v3 + xu loai"):
            dem = {}
            undo3 = G3.patch(**V3) if ten != "v1 (P0)" else (lambda: None)
            undo = patch(pkl, CFG["langs"], dem) if ten == "v3 + xu loai" else (lambda: None)
            try:
                for c in (ctxA, ctxB):
                    c._r3 = {}; c.__dict__.pop("_xl_done", None)
                ra, rb = run(ctxA), run(ctxB)
            finally:
                undo(); undo3()
            kb = [r for r in rb if src[r["id"]] != "vss"]
            vi_b = [r for r in kb if r["set"] == "v6natvi"]; en = [r for r in ra if r["set"] == "v6naten"]
            mb, me = RC.metrics(vi_b), RC.metrics(en)
            Sb, Se = sum(contrib1011(r) for r in vi_b), sum(contrib1011(r) for r in en)
            tho, xl = BE.dem(ra, lambda i: src[i] not in BE.XL), BE.dem(ra, lambda i: src[i] in BE.XL)
            L.append(f"| {ten} | {pct(B3.dem(ra, lambda i: True))} | {pct(B3.dem(kb, lambda i: True))} | {mb['4']:.3f} | {mb['7a']:.3f} | {mb['7b']:.3f} | "
                     f"{Sb[0] / Sb[1]:.3f} / {Sb[2] / Sb[3]:.3f} | {Sb[4] / max(Sb[5], 1):.3f} | {pct(tho)} · {pct(xl)} | {me['4']:.3f} | {me['7a']:.3f} | {me['7b']:.3f} | "
                     f"{Se[0] / Se[1]:.3f} / {Se[2] / Se[3]:.3f} | {Se[4] / max(Se[5], 1):.3f} | {dem or '-'} |")
            fold_rows.append((ten, [(RC.metrics([r for r in vi_b if ctxB.fold[r['id']] == f]), RC.metrics([r for r in en if ctxA.fold[r['id']] == f])) for f in range(5)]))
            print(L[-1], flush=True)
        L += ["", "Theo fold (vi (b) 7a / 7b · en 7a / 7b):", "", "| ban | " + " | ".join(f"fold {f}" for f in range(5)) + " |", "|---|" + "---|" * 5]
        for ten, fr in fold_rows:
            L.append(f"| {ten} | " + " | ".join(f"{g(a, '7a'):.3f} / {g(a, '7b'):.3f} · {g(b, '7a'):.3f} / {g(b, '7b'):.3f}" for a, b in fr) + " |")
        L.append("")
        del ctxA, ctxB
        gc.collect()
    p = os.path.join(C.DEM, "XU_LOAI.md")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    P = np.zeros((500, 6), np.float32); P[100, 0] = 0.9; P[300, 1] = 0.8
    v = dac(P, 100, 0.5, 0.5, True)
    assert v.shape == (23,) and np.isfinite(v).all() and v[-1] == 1.0
    r = {"via": "ranh_gioi_ghep", "start": 100 * DT + DT / 2 - 0.25, "end": 100 * DT + DT / 2 + 0.25, "level2": "03_ghep_giong_that", "kind": "segment", "margin": 0.4}
    c, t, le = dinh_dong(r, P)
    assert (c, t, le) == (0, 100, True), (c, t, le)
    cap = {**r, "start": 100 * DT + DT / 2, "end": 180 * DT}                     # dong cap: tam khong trung dinh -> khong doi
    assert dinh_dong(cap, P)[2] is False
    x = doi_loai(r, P, 10.0, 100, 1, 0.5, None)
    assert x["via"] == "ranh_gioi_xoa" and abs((x["start"] + x["end"]) / 2 - 100.5 * DT) < 1e-9 and x["margin"] == 0.4
    print("xu_loai selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["hoc", "bao", "selftest"])
    ap.add_argument("--bound", nargs="+", default=["gt_p4_t5", "gt_p4_fcombo"])
    a = ap.parse_args()
    {"hoc": lambda: [hoc(b) for b in a.bound], "bao": lambda: bao(a.bound), "selftest": selftest}[a.buoc]()
