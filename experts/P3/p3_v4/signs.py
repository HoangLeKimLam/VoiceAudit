# -*- coding: utf-8 -*-
"""SIGNS (P3 v4) — dau hieu dinh luong do that tu .wav cho ho so K9 (P1), ke thua p3_v2/signs.py + bo sung formant_warp va musical_noise.
CLI: python experts/P3/p3_v4/signs.py selftest"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(os.path.dirname(HERE), "p3_v2")
SRC = os.path.join(HERE, "src")
for p in (V2, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

_sp = importlib.util.spec_from_file_location("_p3v2_signs_impl", os.path.join(V2, "signs.py"))
_S2 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_S2)

SIGNS = _S2.SIGNS
GIAI = _S2.GIAI
REF = _S2.REF
seg_values = _S2.seg_values
file_values = _S2.file_values
percentile = _S2.percentile
signs = _S2.signs
build_ref = _S2.build_ref


def selftest() -> None:
    _S2.selftest()
    print("p3_v4 signs selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "build-ref":
        build_ref()
    else:
        selftest()
