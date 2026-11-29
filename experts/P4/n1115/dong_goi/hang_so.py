# -*- coding: utf-8 -*-
"""Dong goi H6I8 (b): hang so chuan hoa z cua 4 buoc gop muon, tinh dung nhu ma OOF (thanh_vien.he_so, wx.them, x0.z_theo_fold, h6i8.py)
tren CUNG bang ung vien / du doan OOF / nen seed 0; fold k = ung vien tep that fold != k (nhu OOF), fold 5 = MOI fold (ban toan bo du lieu).
Kiem: phat lai gop muon bang ham cua goi (score.gop / score.zs) + hang so + du doan OOF trong bang -> phai TRUNG
oof/h32f3b_vft4v.pkl[:, 0] va oof/h6i8f_vft4v.pkl[:, 1] tren moi tep.
  python experts/P4/n1115/dong_goi/hang_so.py   -> experts/P4/h6i8_v1/weights/hang_so.json + bang so khop"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "h6i8_v1"))
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CA = os.path.join(C.P4, "cache")
DB, M01, Q03, D6 = (os.path.join(CA, d) for d in ("n1113_f3_h32_bag3", "n1111_m01_nen_vi", "n1111_q03_xoa_tvien", "n1113_h6i8"))
OUT = os.path.join(C.P4, "h6i8_v1", "weights", "hang_so.json")
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
tab_ = lambda d: pickle.load(open(os.path.join(d, "ung.pkl"), "rb"))  # noqa: E731


def nap_pred(d: str, n: int, col: int = 1, ten: str = "pred_f{f}.npy", hang: bool = True) -> np.ndarray:
    p = np.full(n, np.nan)
    for f in range(5):
        a = np.load(os.path.join(d, ten.format(f=f)))
        if hang:                                                          # bo cuc [chi so; du doan] (a1 / a2z / f3)
            p[a[0].astype(int)] = a[col]
        else:                                                             # bo cuc cot [chi so, xoa, ghep] (x1)
            p[a[:, 0].astype(int)] = a[:, col]
    return p


def lay(v: dict, tab: dict, col: int) -> np.ndarray:
    return np.array([float(v[i][t, col]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])


def q(x) -> list:
    return [float(np.median(x)), float(np.percentile(x, 99))]


def hs_zf(m, lv, ref, fold) -> dict:
    """[s, tv, p99] moi fold cho z_theo_fold (None neu < 20 ung vien)."""
    out = {}
    for f in range(6):
        r = ref & (fold != f) & ~np.isnan(m)
        out[f] = None if r.sum() < 20 else [float(np.percentile(lv[r], 99) - np.median(lv[r]))] + q(m[r])
    return out


def main() -> None:
    items = C.items_nat(); H = {"tv": {}, "w": {}, "x0": {}, "h6": {}}
    vh, vq = oof("vft4vh"), oof("vft4vq")
    # ---- G6 zipwh bag3 (thanh_vien.gop / he_so), bang n1113_f3_h32_bag3, nen vft4vh cot 0
    t6 = tab_(DB); n = len(t6["id"]); wh, zf = nap_pred(DB, n), nap_pred(os.path.join(DB, "a2z"), n)
    pv = lay(vh, t6, 0); lv = S.P.lg_x(pv); ok6 = (pv > 2e-4) & ~np.isnan(wh) & ~np.isnan(zf)
    thatvi = t6["vi"] & t6["real"] & ~t6["vss"] & ok6
    for f in range(6):
        r = thatvi & (t6["fold"] != f)
        H["tv"][f] = {"sv": float(np.percentile(lv[r], 99) - np.median(lv[r])), "wh": q(wh[r]), "zf": q(zf[r]), "n_ref": int(r.sum())}
    # ---- G7 W (wx.them), bang cu n1111_m01_nen_vi, A1 seed 0
    t7 = tab_(M01); new = nap_pred(M01, len(t7["id"]))
    pv7 = lay(vh, t7, 0); lv7 = S.P.lg_x(pv7); okw = (pv7 > 2e-4) & ~np.isnan(new) & ~t7["vi"]; that = ~t7["vi"] & t7["real"] & okw
    for f in range(6):
        r = that & (t7["fold"] != f)
        H["w"][f] = {"s": float(np.percentile(lv7[r], 99) - np.median(lv7[r])), "a1": q(new[r]), "n_ref": int(r.sum())}
    # ---- X4 X0 en (day.day), bang cu n1111_q03_xoa_tvien, nen vft4vq cot 1
    tx = tab_(Q03); PX = np.load(os.path.join(Q03, "pred.npz"))
    p1 = lay(vq, tx, 1); l1 = S.P.lg_x(p1); refx = tx["real"] & (p1 >= 0.02) & ~tx["vi"]
    za1, zaz = hs_zf(PX["a1"], l1, refx, tx["fold"]), hs_zf(PX["a2z"], l1, refx, tx["fold"])
    for f in range(6):
        H["x0"][f] = {"a1": za1[f], "a2z": zaz[f], "n_ref": int((refx & (tx["fold"] != f)).sum())}
    # ---- X5 H6 vi (h6i8.py), bang n1113_h6i8 (dinh 3 nen int8)
    th = tab_(D6); nh = len(th["id"]); P6 = np.load(os.path.join(D6, "pred.npz"))
    src = {"a2z": P6["a2z"], "x1x": nap_pred(os.path.join(D6, "x1"), nh, 1, hang=False), "x1g": nap_pred(os.path.join(D6, "x1"), nh, 2, hang=False)}
    ph = lay(vq, th, 1); lh = S.P.lg_x(ph); refh = th["real"] & (ph >= 0.02) & th["vi"] & ~th["vss"]
    zh = {k: hs_zf(m, lh, refh, th["fold"]) for k, m in src.items()}
    for f in range(6):
        H["h6"][f] = {**{k: zh[k][f] for k in src}, "n_ref": int((refh & (th["fold"] != f)).sum())}
    json.dump(H, open(OUT, "w", encoding="utf-8"), indent=1)
    print("->", OUT)

    # ================= phat lai bang ham cua goi
    def bang(tab):
        b = {}
        for k, (i, t) in enumerate(zip(tab["id"], tab["t"])):
            b.setdefault(i, {})[int(t)] = k
        return b
    B6, B7, BX, BH = bang(t6), bang(t7), bang(tx), bang(th)

    def khop(Bi, D):
        ks = []
        for t in D:
            k = next((Bi[t + d] for d in (0, 1, -1, 2, -2) if t + d in Bi), None)
            ks.append(k)
        return ks
    hg, hx = oof("h32f3b_vft4v"), oof("h6i8f_vft4v"); R = {}
    for i in hg:
        it = items[i]; lang = it["meta"].get("lang"); f = it["fold"]
        c0 = np.asarray(vh[i], np.float32)[:, 0]; D = S.P.dinh(c0); add = np.full(len(D), np.nan)
        if lang == "vi":
            c = H["tv"][f]
            for j, k in enumerate(khop(B6.get(i, {}), D)):
                if k is not None and ok6[k]:
                    add[j] = 0.5 * S.zs(wh[k], [c["sv"], *c["wh"]]) + 0.5 * S.zs(zf[k], [c["sv"], *c["zf"]])
        else:
            c = H["w"][f]
            for j, k in enumerate(khop(B7.get(i, {}), D)):
                if k is not None and okw[k]:
                    add[j] = 0.5 * S.zs(new[k], [c["s"], *c["a1"]])
        g0 = S.gop(c0, D, add, S.G_CONG)
        c1 = np.asarray(vq[i], np.float32)[:, 1]; D1 = S.P.dinh_x(c1); a1 = np.full(len(D1), np.nan); gx = S.G_CONG
        if lang == "vi" and i in BH:
            c = H["h6"][f]; gx = 0.0
            for j, k in enumerate(khop(BH[i], D1)):
                if k is not None:
                    Z = [S.zs(src[m][k], c[m]) for m in src if c[m] is not None]
                    a1[j] = np.nan if np.isnan(Z).all() else np.nanmean(Z)
        elif lang == "en" and i in BX:
            c = H["x0"][f]
            for j, k in enumerate(khop(BX[i], D1)):
                if k is not None:
                    a1[j] = 0.25 * (S.zs(PX["a1"][k], c["a1"]) + S.zs(PX["a2z"][k], c["a2z"]))
        g1 = S.gop(c1, D1, a1, gx)
        for col, a, b in ((0, g0, hg[i]), (1, g1, hx[i])):
            b = np.asarray(b, np.float32)[:, col]; m = min(len(a), len(b))
            R.setdefault((col, lang), []).append(float(np.abs(S.f16(a[:m]) - b[:m]).max()) if m else 0.0)
    print("| cot | ngon ngu | tep | max\\|Δ\\| phat lai vs OOF | tep lech > 1e-3 |\n|---|---|---|---|---|")
    for (col, lang), d in sorted(R.items()):
        d = np.array(d); print(f"| {'ghep' if col == 0 else 'xoa'} | {lang} | {len(d)} | {d.max():.2e} | {(d > 1e-3).sum()} |")


if __name__ == "__main__":
    main()
