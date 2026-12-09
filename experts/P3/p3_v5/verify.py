# -*- coding: utf-8 -*-
"""VERIFY (P3 v5) — bo xac minh doc lap K7/V5 thuan vat ly, ke thua p3_v4/verify.py + kiem tra 2-mep vs 1-mep (edge_guard).
CLI: python experts/P3/p3_v5/verify.py selftest"""
from __future__ import annotations

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)
V4 = os.path.join(P3, "p3_v4")
SRC = os.path.join(HERE, "src")
for p in (V4, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

_sp = importlib.util.spec_from_file_location("_p3v4_verify_v5", os.path.join(V4, "verify.py"))
_V4 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(_V4)

verify = _V4.verify


def selftest() -> None:
    _V4.selftest()
    print("p3_v5 verify selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest()
