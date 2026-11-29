# -*- coding: utf-8 -*-
"""P4 - dung fuse1' = FT-3r (+) TCN cho 5 fold (thay FT-2 trong fuse1). fuse1 = 0,5 logit(FT-2) + 0,5 logit(TCN-reg) tren cot chung (pipeline.py:376) ->
logit(TCN) = 2 logit(fuse1) - logit(FT-2) (kiem fold 0: cot chi-FT 4 / 5 trung fuse1 0,0005 / 0,0001) -> fuse1' = sigmoid(0,5 logit(FT-3r) + 0,5 logit(TCN)).
Ra (chi cot 0 ghep, 1 xoa — hai kenh cua P4):
  experts/P4/oof/fu_<tag>.pkl, fu_<tag>_<bo>.pkl   {id: (T, 2)}  -> dung cho cham_bo_moi --p6-tron <tag> (de cu + dac trung verify_v1)
  experts/P4/oof/f1p_<tag>.pkl                     {id: (T, 2)}  -> ghep_thu --col (fuse1' dung rieng, khong verify)
  python -m experts.P4.ft3_ghep --tag ft3d
  python -m experts.P4.ft3_ghep selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

from experts.P4 import common as C

EPS = 1e-4
BO = ("p4_catlang_B", "p4_xoakhop_mophong", "p4_suatay_mophong", "p4_vangtruoc", "p4_tachkenh", "p4_dieukien", "p4_suatay_claude",
      "p4_that_ngoai_datahive", "p4_that_ngoai_yodas2", "p4_that_ngoai_icsi", "p4_that_ngoai_cvvi", "p4_that_ngoai_cven",
      "p4_tepdai_dev_vi", "p4_tepdai_dev_en", "amilong", "p4_dieukien_kenh", "p4_hoc_vangsau")


def lg(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ghep(fuse1: np.ndarray, ft2: np.ndarray, ft3: np.ndarray) -> np.ndarray:
    """(T, 2) fuse1' cot ghep / xoa (ham thuan)."""
    n = min(len(fuse1), len(ft2), len(ft3))
    z = 2 * lg(fuse1[:n, :2]) - lg(ft2[:n, :2])                         # logit TCN-reg
    return (1 / (1 + np.exp(-(0.5 * lg(ft3[:n, :2]) + 0.5 * z)))).astype(np.float16)


def nap_fold(tag: str, bo: str | None) -> dict:
    out = {}
    for f in range(5):
        p = (os.path.join(C.BASE, ".tmp_v6", "cache", f"boundary_oof_{tag}_f{f}.pkl") if bo is None
             else os.path.join(C.OOF_DIR, f"ft_{tag}_f{f}_{bo}.pkl"))
        if os.path.exists(p):
            out.update(pickle.load(open(p, "rb")))
    return out


def main(tag: str) -> None:
    f1 = C.fuse1()
    ft2, ft3 = nap_fold("ft2", None), nap_fold(tag, None)
    nat = {i: ghep(f1[i], ft2[i], ft3[i]) for i in ft3 if i in ft2 and i in f1}
    print(f"natvi / naten: fuse1' {len(nat)} tep (fuse1 {len(f1)}, ft2 {len(ft2)}, {tag} {len(ft3)})")
    pickle.dump(nat, open(os.path.join(C.OOF_DIR, f"fu_{tag}.pkl"), "wb"))
    full = {i: np.asarray(v, np.float16) for i, v in f1.items()}            # f1p: fuse1 voi cot 0 / 1 thay bang fuse1' (cot khac giu nguyen)
    for i, v in nat.items():
        a = full[i].copy(); n = min(len(a), len(v)); a = a[:n]; a[:, :2] = v[:n]; full[i] = a
    pickle.dump({i: v[:, :2] for i, v in full.items()}, open(os.path.join(C.OOF_DIR, f"f1p_{tag}.pkl"), "wb"))
    for bo in BO:
        pf = os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl")
        if not os.path.exists(pf):
            continue
        fb, a2, a3 = pickle.load(open(pf, "rb")), nap_fold("ft2", bo), nap_fold(tag, bo)
        o = {i: ghep(fb[i], a2[i], a3[i]) for i in a3 if i in a2 and i in fb}
        pickle.dump(o, open(os.path.join(C.OOF_DIR, f"fu_{tag}_{bo}.pkl"), "wb"))
        print(f"{bo}: {len(o)}/{len(fb)} tep")


def selftest() -> None:
    rng = np.random.default_rng(0)
    ft2, tcn, ft3 = (rng.uniform(0.01, 0.99, (50, 6)).astype(np.float32) for _ in range(3))
    f1 = 1 / (1 + np.exp(-(0.5 * lg(ft2) + 0.5 * lg(tcn))))
    out = ghep(f1, ft2, ft3)
    ref = 1 / (1 + np.exp(-(0.5 * lg(ft3[:, :2]) + 0.5 * lg(tcn[:, :2]))))
    assert np.abs(out.astype(np.float32) - ref).max() < 2e-3
    assert np.allclose(ghep(f1, ft2, ft2).astype(np.float32), f1[:, :2], atol=2e-3)       # FT-3r = FT-2 -> fuse1' = fuse1
    print("ft3_ghep selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", nargs="?", default="chay", choices=["chay", "selftest"])
    ap.add_argument("--tag", default="ft3d")
    a = ap.parse_args()
    selftest() if a.buoc == "selftest" else main(a.tag)
