# -*- coding: utf-8 -*-
"""P4 - ghep MUON o tang verify: moi kenh lay TRUNG BINH XAC SUAT khung cua cac ban verify da hoc (fcombo = verify_v1, v<tag> = verify_v1
hoc lai tren fuse1' / fuse1''). Ban do verify thua (dinh + 2 khung ke) -> trung binh = bo phieu mem: dinh chi mot ban thay bi chia k.
Moi ban deu OOF 5 fold -> ban tron van OOF; nguong dat lai trong ghep_thu nhu moi cot.
  python -m experts.P4.ft3_tron --ten t1 --ghep fcombo --xoa ve5
  -> experts/P4/oof/<ten>.pkl {id: (T, 2)} (+ <ten>_<bo>.pkl khi moi ban co bo do)"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

from experts.P4 import common as C
from experts.P4.ft3_ghep import BO


def tep(arm: str, bo: str | None = None) -> str:
    ten = ("fcombo_v_vbal" if arm == "fcombo" else arm) if bo is None else f"{arm}_{bo}"
    return os.path.join(C.OOF_DIR, f"{ten}.pkl")


def tron(g: list, x: list) -> dict:
    """g, x: danh sach {id: (T, 2)} cho kenh ghep / xoa -> {id: (T, 2)} float16 (ham thuan)."""
    out = {}
    for i in set.intersection(*(set(d) for d in g + x)):
        T = min(len(d[i]) for d in g + x)
        out[i] = np.stack([np.mean([np.asarray(d[i][:T, 0], np.float32) for d in g], 0),
                           np.mean([np.asarray(d[i][:T, 1], np.float32) for d in x], 0)], 1).astype(np.float16)
    return out


def main(ten: str, ghep: list, xoa: list) -> None:
    nap = lambda arms, bo=None: [pickle.load(open(tep(a, bo), "rb")) for a in arms]
    o = tron(nap(ghep), nap(xoa))
    pickle.dump(o, open(os.path.join(C.OOF_DIR, f"{ten}.pkl"), "wb"))
    n = 0
    for bo in BO:
        if all(os.path.exists(tep(a, bo)) for a in set(ghep + xoa)):
            pickle.dump(tron(nap(ghep, bo), nap(xoa, bo)), open(tep(ten, bo), "wb")); n += 1
    print(f"{ten}: ghep = tb {ghep}, xoa = tb {xoa}: nat {len(o)} tep, {n}/{len(BO)} bo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ten", required=True)
    ap.add_argument("--ghep", nargs="+", required=True)
    ap.add_argument("--xoa", nargs="+", required=True)
    a = ap.parse_args()
    main(a.ten, a.ghep, a.xoa)
