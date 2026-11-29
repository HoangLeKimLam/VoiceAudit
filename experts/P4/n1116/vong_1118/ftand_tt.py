# -*- coding: utf-8 -*-
"""dieu phoi 18/11 22:40 (CONTEXT #357): BAN SAO thuc_te/ft.py cho CONG VA (fmin): ftd = (2, T) = [logit ft 3 s, logit ft 8 s]; H = {"3": hs_ft.json, "8": hs_ft_w8.json};
z ft = min(z3, z8) tai dinh. TAG mac dinh "_and" (day_ft_and_<bo>.pkl, hs_ft_and.json do and_tt.py dung). Chi dung ftbe() + FD / TAG / HSF.
Goc: thuc_te — thanh vien FTBE (w2v-BERT LoRA, experts/P4/n1116/ssl_ft) cho bo thu thuc te, che do san pham.
  bien moi truong FT_CD / FT_TAG / FT_OOF: doi dau (mac dinh ssl_ft m_f{k}.pt, oof_ft.npy); ra day_ft{FT_TAG}_<B>.pkl, hs_ft{FT_TAG}.json
  day --bo B [B ...]  (GPU) cham DAY bang ssl_ft.day (khong sua, chi thay tap tep + thu muc ra): dau fold k = person_fold tep
                      -> cache/n1116_thuc_te/ft/day_ft_<B>.pkl {id: (T,) logit f16}
  hs                  hang so z cua ft (vi: ref nhu h6ft.py vi; en: ref tren cot 1 q06i8d_vft4v) fold 0-4, bang n1113_h6i8, seed vft4v
                      + phat lai h6ftbe_vft4v[:, 1] tu bang (kiem cong thuc) -> cache/n1116_thuc_te/hs_ft.json
FTBE (h6ft.py --vi a2z,x1x,x1g,ft --en --enm ft): vi = nanmean z(a2z, x1x, x1g, ft) tai dinh nen xoa, lam 1, khong cong;
en = cot xoa X0 (= TR3) + z(ft) tai dinh cua no, lam 1, khong cong."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
import tt  # noqa: E402
from tt import C, S  # noqa: E402

FD = os.path.join(tt.CD, "ft")
SFT = os.path.abspath(os.environ.get("FT_CD", os.path.join(C.P4, "cache", "n1116_ssl_ft")))      # thu muc trong so m{FT_TAG}_f{k}.pt (vd ft_ben: FT_CD=.../n1116_ft_ben FT_TAG=_ba)
TAG = os.environ.get("FT_TAG", "_and")
OOF_FT = os.environ.get("FT_OOF", os.path.join(SFT, f"oof_ft{TAG}.npy"))         # diem OOF bang (a) cua dau nay -> hang so z
HSF = os.path.join(tt.CD, f"hs_ft{TAG}.json")


def day(a) -> None:
    sys.path.insert(0, os.path.join(C.P4, "n1116", "ssl_ft"))
    import ssl_ft as SF
    os.makedirs(FD, exist_ok=True)
    for f in range(5):
        d = os.path.join(FD, f"m{TAG}_f{f}.pt")
        if not os.path.exists(d):
            os.symlink(os.path.join(SFT, f"m{TAG}_f{f}.pt"), d)
    SF.CD = FD
    for b in a.bo:
        if os.path.exists(os.path.join(FD, f"day_ft{TAG}_{b}.pkl")):
            continue
        tb = tt.tep_bo(b); f1 = C.fuse1() if b.endswith("__goc") else pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{b}.pkl"), "rb"))
        SF.tap_day = lambda _a, tb=tb, f1=f1: {i: {"wav": v[0], "fold": v[2]} for i, v in tb.items() if i in f1}
        SF.day(argparse.Namespace(lim=0, tag=TAG, bo=b))


def hs() -> None:
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    D6 = os.path.join(C.P4, "cache", "n1113_h6i8"); tab = pickle.load(open(os.path.join(D6, "ung.pkl"), "rb")); n = len(tab["id"])
    ft = np.load(OOF_FT)[:n]
    lay = lambda v: np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])  # noqa: E731
    v, dep = tt.oof("q06i8d_zw_vft4vq"), tt.oof("q06i8d_vft4v")
    pv, pd_ = lay(v), lay(dep); lv, ld = X0.lg(pv), X0.lg(pd_)
    R = {"vi": tab["real"] & (pv >= X0.SAN) & tab["vi"] & ~tab["vss"], "en": tab["real"] & (pd_ >= X0.SAN) & ~tab["vi"]}
    H = {}
    for lg, l_ in (("vi", lv), ("en", ld)):
        H[lg] = {}
        for f in range(5):
            r = R[lg] & (tab["fold"] != f) & ~np.isnan(ft)
            H[lg][f] = [float(np.percentile(l_[r], 99) - np.median(l_[r])), float(np.median(ft[r])), float(np.percentile(ft[r], 99))]
    json.dump(H, open(HSF, "w"), indent=1)
    # kiem: z = zs(ft, hang so) phai trung X0.z_theo_fold tren bang
    for lg, l_ in (("vi", lv), ("en", ld)):
        z = X0.z_theo_fold(ft, l_, R[lg], tab["fold"]); z2 = np.array([S.zs(ft[k], H[lg][int(tab["fold"][k])]) for k in range(n)])
        m = ~np.isnan(z); print(f"kiem hang so ft {lg}: max|Δz| {np.abs(z[m] - z2[m]).max():.2e} tren {m.sum()} ung vien")
    print("->", HSF)


def ftbe(r: dict, lang: str, ftd: np.ndarray | None, fold: int, H: dict, M: dict) -> np.ndarray:
    """cot xoa FTBE voi z ft = min(z ft 3 s, z ft 8 s) (CONG VA)."""
    P = np.asarray(r["P"], np.float32)
    if ftd is None:
        return P[:, 1]
    ftd = np.asarray(ftd, np.float32)
    at = lambda D, j: np.array([ftd[j][min(int(t), ftd.shape[1] - 1)] for t in D], np.float64)  # noqa: E731
    zmin = lambda D, lg: np.minimum(S.zs(at(D, 0), H["3"][lg][str(fold)]), S.zs(at(D, 1), H["8"][lg][str(fold)]))  # noqa: E731
    if lang == "vi" and r["h6"] is not None:
        h = r["h6"]; c = M[fold]
        Z = np.vstack([S.zs(h["a2z"], c["a2z"]), S.zs(h["x1x"], c["x1x"]), S.zs(h["x1g"], c["x1g"]), zmin(h["D"], "vi")])
        with np.errstate(all="ignore"):
            add = np.where(np.isnan(Z).all(0), np.nan, np.nanmean(Z, 0)) if len(h["D"]) else np.zeros(0)
        return S.gop(P[:, 3].copy(), h["D"], add, 0.0)
    if lang == "en":
        c1 = P[:, 1].copy(); D = S.P.dinh_x(c1)
        return S.gop(c1, D, zmin(D, "en"), 0.0)
    return P[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["day", "hs"]); ap.add_argument("--bo", nargs="*", default=[])
    a = ap.parse_args()
    day(a) if a.buoc == "day" else hs()
