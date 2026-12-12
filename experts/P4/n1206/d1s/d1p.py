# -*- coding: utf-8 -*-
"""06/12 D1P — BAN PHU cua D1S (lanes/P4/moi_0612/BAO_D1S.md muc 5; KHONG dung de chon). Giong het d1s.py (dac trung, offset H6, rieng vi / en, long fold,
dinh tam c) — chi doi MAT MAT: pAUC mot phia o muc TEP. Am = diem cao nhat cua tung tep THAT trong tap hoc (dong theo tham so hien tai); lay K = ceil(BETA * so tep
that) tep am diem cao nhat; mat mat = tong theo ung vien duong p cua TB_n softplus(-(s_p - s_n)) + LAM/2 |w|^2, s = offset + w.x chuan hoa (khong he so tu do).
  python d1p.py dung | a1r --s S | giai_phau | bao   (nhu d1s.py; ten: h6w6b2m3d1p_<s>, gt_p4_w6b2m3d1p_<s>_ns005, cache/n1206_d1p, n1126_gmh/d1p)"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1s as D  # noqa: E402

BETA = 0.05
D.TAG, D.GMD, D.NHAN = "d1p", "d1p", "D1P (phụ)"
D.RA = "gt_p4_w6b2m3d1p_{s}_ns005"; D.CD = D.CD.replace("n1206_d1s", "n1206_d1p")


def hoc_pauc(X, y, o, ids, real):
    from scipy.optimize import minimize
    from scipy.special import expit
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0; A = (X - mu) / sd; P = np.where(y == 1)[0]
    nr = np.where(real)[0]; nr = nr[np.argsort(ids[nr], kind="stable")]; _, st = np.unique(ids[nr], return_index=True); G = np.split(nr, st[1:])
    K = int(np.ceil(BETA * len(G)))

    def f(w):
        s = o + A @ w; mx = np.array([g[np.argmax(s[g])] for g in G]); top = mx[np.argsort(-s[mx])[:K]]
        d = s[P][:, None] - s[top][None, :]; gd = -expit(-d) / K
        return np.logaddexp(0, -d).mean(1).sum() + 0.5 * D.LAM * w @ w, A[P].T @ gd.sum(1) - A[top].T @ gd.sum(0) + D.LAM * w
    w = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
    return (lambda Xn: ((Xn - mu) / sd) @ w), (np.r_[0.0, w], mu, sd)


D.hoc_lr = hoc_pauc

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "a1r", "giai_phau", "bao"]); ap.add_argument("--s", default="vft4v")
    a = ap.parse_args(); {"dung": D.dung, "a1r": D.a1r, "giai_phau": D.giai_phau, "bao": D.bao}[a.cmd](a)
