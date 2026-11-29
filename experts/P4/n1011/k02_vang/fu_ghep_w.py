# -*- coding: utf-8 -*-
"""k02_vang K2: fuse1' NGHIENG FT — sig(a logit FT + (1 - a) logit TCN-reg) thay 0,5 / 0,5 cua ft3_ghep (k02_vang.md §1.2: duoi vang TCN-reg chet 0,03
tai moc, FT-4v giu 0,77-0,84, nen trung binh logit keo fuse1' ve 0,29). Ghi cung dinh dang ft3_ghep de cham_bo_moi --p6-tron <out> doc:
  experts/P4/oof/fu_<out>.pkl (natvi / naten), fu_<out>_<bo>.pkl
  .venv/bin/python experts/P4/n1011/k02_vang/fu_ghep_w.py --ft ft4v --a 0.8 --out k02a8
  .venv/bin/python experts/P4/n1011/k02_vang/fu_ghep_w.py selftest"""
import argparse
import os
import pickle
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
import numpy as np  # noqa: E402

from experts.P4 import common as C  # noqa: E402
from experts.P4 import ft3_ghep as G  # noqa: E402

BO = ("p4_dieukien", "p4_dieukien_kenh", "p4_that_ngoai_icsi", "amilong")


def ghep_w(fuse1: np.ndarray, ft2: np.ndarray, ft: np.ndarray, a: float) -> np.ndarray:
    n = min(len(fuse1), len(ft2), len(ft))
    z = 2 * G.lg(fuse1[:n, :2]) - G.lg(ft2[:n, :2])                     # logit TCN-reg
    return (1 / (1 + np.exp(-(a * G.lg(ft[:n, :2]) + (1 - a) * z)))).astype(np.float16)


def selftest() -> None:
    rng = np.random.default_rng(0)
    f1, f2, f3 = (rng.uniform(0.01, 0.99, (40, 6)).astype(np.float32) for _ in range(3))
    assert np.abs(ghep_w(f1, f2, f3, 0.5).astype(np.float32) - G.ghep(f1, f2, f3).astype(np.float32)).max() < 2e-3
    assert np.abs(ghep_w(f1, f2, f3, 1.0).astype(np.float32) - f3[:, :2]).max() < 2e-3
    print("fu_ghep_w selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("--ft", default="ft4v"); ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    assert a.out.startswith("k02"), "tag ra phai bat dau bang k02"
    f1, f2, ft = C.fuse1(), G.nap_fold("ft2", None), G.nap_fold(a.ft, None)
    nat = {i: ghep_w(f1[i], f2[i], ft[i], a.a) for i in ft if i in f2 and i in f1}
    pickle.dump(nat, open(os.path.join(C.OOF_DIR, f"fu_{a.out}.pkl"), "wb"))
    print(f"natvi / naten: {len(nat)} tep -> fu_{a.out}.pkl (a {a.a})")
    for bo in BO:
        fb, b2, b3 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")), G.nap_fold("ft2", bo), G.nap_fold(a.ft, bo)
        o = {i: ghep_w(fb[i], b2[i], b3[i], a.a) for i in b3 if i in b2 and i in fb}
        pickle.dump(o, open(os.path.join(C.OOF_DIR, f"fu_{a.out}_{bo}.pkl"), "wb"))
        print(f"{bo}: {len(o)}/{len(fb)} tep")
