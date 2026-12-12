# -*- coding: utf-8 -*-
"""D2E 06/12: cot xoa H6 (W6B2M3) KHONG bao hoa fp16. CHAY TRONG CAY VA_i8du (nhu job 90_i8_52_h6ft8).
Giong het h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft (dung lai nguon / cot1 cua no), chi khac:
  (1) toan bo cot 1 tinh trong float64 (h6ft8 ep float32 truoc khi luu -> p > 1 - 3e-8 thanh 1,0);
  (2) nen don dieu cho p > 0,5: p' = sigmoid(l / K), l = log(p / (1 - p)) tinh float64, chi kep an toan 1e-15
      (--nen cua h6ft8 kep l qua X0.lg o 1e-4 -> moi p > 0,9999 hoa o sigmoid(9,21 / k): bao hoa doi cho, khong mat);
  K = 3 (gia tri ma --nen duoc viet ra cho: 9q_10_a3_nen, de_cu_ft #342). Ap CA vi lan en (moi khung cot 1).
Kiem tai lap: fp16(cot 1 float64, khong nen) so voi oof/h6w6b2m3_<s>.pkl hien co. Ghi them l (float32) cua cot 1 -> cache/n1206_d2e/l_<s>.pkl.
  FT_CD=$C/n1118_vong/ft8 FT_TAG=_w6b2m3 python experts/P4/n1206/d2e/h6n.py --ra h6w6b2m3n"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118"))
import h6ft8 as H  # noqa: E402  (dat Q03_CD / Q03X1_CD nhu ban goc)

C, X0 = H.C, H.X0
K, VIM = 3.0, ("a2z", "x1x", "x1g", "ft")


def logit64(p):
    p = np.clip(p, 1e-15, 1 - 1e-15); return np.log(p / (1 - p))


def nen(p, k=K):
    q = p.copy(); h = q > 0.5; q[h] = 1 / (1 + np.exp(-logit64(q[h]) / k)); return q


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--ra", required=True); ap.add_argument("--seeds", default=",".join(H.SEEDS)); a = ap.parse_args()
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = H.nguon(tab)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    L = tab["vi"]; vids = set(tab["id"][L].tolist()); E = ~tab["vi"]; eids = set(tab["id"][E].tolist())
    LD = os.path.join(KHO, "experts", "P4", "cache", "n1206_d2e"); os.makedirs(LD, exist_ok=True)
    for s in a.seeds.split(","):
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb"))
        dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
        gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32f3b_{s}.pkl"), "rb"))
        cu = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & L & ~tab["vss"]
        Z = np.nanmean([X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in VIM], 0); add, ok = H.LAM * Z, ~np.isnan(Z)
        pd_ = np.array([float(dep[i][t, 1]) if (i in dep and t < len(dep[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        ld = X0.lg(pd_); Ze = X0.z_theo_fold(SRC["ft"], ld, tab["real"] & (pd_ >= X0.SAN) & E, tab["fold"]); adde, oke = H.LAM * Ze, ~np.isnan(Ze)
        n = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0); ne = dict(n); out, lg_, lech, tong = {}, {}, 0, 0
        for i, d in dep.items():
            P = np.asarray(d, np.float64)[:, :2].copy()
            if i in gh:
                G = np.asarray(gh[i], np.float64); m = min(len(P), len(G)); P[:m, 0] = G[:m, 0]
            if i in vids and i in v:
                c0 = np.asarray(v[i], np.float64)[:, 1].copy(); c = H.cot1(c0, X0.dinh(c0), i, key, add, ok, 0.0, n)
                m = min(len(P), len(c)); P[:m, 1] = c[:m]
            elif i in eids:
                c0 = P[:, 1].copy(); P[:, 1] = H.cot1(c0, X0.dinh(c0), i, key, adde, oke, 0.0, ne)
            x = np.asarray(cu[i], np.float32)[:, 1]; lech += int((P[:, 1].astype(np.float16).astype(np.float32) != x).sum()); tong += len(x)
            lg_[i] = logit64(P[:, 1]).astype(np.float32)
            P[:, 1] = nen(P[:, 1]); out[i] = P
        pickle.dump(lg_, open(os.path.join(LD, f"l_{s}.pkl"), "wb"))
        print(f"{a.ra}_{s}: K {K}, vi {n}, en {ne}; tai lap fp16 vs h6w6b2m3_{s}: {lech} / {tong} khung lech ->", C.save_oof(f"{a.ra}_{s}", out), flush=True)


if __name__ == "__main__":
    main()
