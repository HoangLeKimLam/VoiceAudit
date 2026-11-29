# -*- coding: utf-8 -*-
"""H6 (HUONG_FABLE_1211, CONTEXT #248): cot xoa tep vi = A2Z + X1 (cong thuc l2.cot1_vi) voi lam = 1,0 CO DINH (dat truoc, khong long, khong chon);
tep en giu X0 (q03x0). Cot ghep giu REF (q02_zwx). Cham theo thuoc "tach" (P0 bat tach dong xoa / ghep luc ghep cuoi).
  python experts/P4/n1112/r2_xoa/h6.py <nen>  -> experts/P4/oof/n1113_h6_<nen>.pkl"""
import os
import pickle
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
LAM = 1.0


def main(nen: str) -> None:
    sys.argv = sys.argv[:1]
    import tran as T
    import l2
    C1 = l2.cot1_vi(T, nen)[LAM]
    x0 = pickle.load(open(os.path.join(T.C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
    g = pickle.load(open(os.path.join(T.C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb"))
    fin, n = {}, 0
    for i, s in x0.items():
        P = np.asarray(g[i], np.float32)[:, :2].copy() if i in g else np.asarray(s, np.float32)[:, :2].copy()
        m = min(len(P), len(s)); P[:m, 1] = np.asarray(s, np.float32)[:m, 1]
        if i in C1:
            c = np.asarray(C1[i], np.float32); k = min(len(P), len(c)); P[:k, 1] = c[:k]; n += 1
        fin[i] = P
    print(f"h6 {nen}: thay cot xoa {n} tep vi (lam {LAM}) ->", T.C.save_oof(f"n1113_h6_{nen}", fin), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
