# -*- coding: utf-8 -*-
"""Kiem ham thuan cua goi P3 v3 (khong can mo hinh / du lieu): python experts/P3/p3_v3/tests/test_p3v3.py"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
import numpy as np  # noqa: E402


def load(name: str):
    sp = importlib.util.spec_from_file_location(f"p3v3_{name}", os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_all() -> None:
    S = load("score")
    S.selftest()
    SG = load("signs")
    SG.selftest()
    X = load("xlsr_tai_tao")
    X.selftest()
    C = load("compose_v3")
    assert abs(float(C.lg(0.5))) < 1e-6
    card = json.load(open(os.path.join(HERE, "card.json"), encoding="utf-8"))
    for lg in ("v6natvi", "v6naten"):
        m = card["metrics_oof_budget"][lg]
        assert m["Req5"] >= 0.92 and m["Req3"] >= 0.97
        fa = m["fa_real"]
        assert max(fa["den"], fa["voi"]) <= 0.0104 and max(fa["nen"], fa["giong"]) <= 0.0063      # ngan sach + 2 do lech chuan
    D = load("do_ngoai")
    assert D.key_of({"kind": "nguyen_ban_dk", "meta": {"edits": [], "level2": []}})[:2] == ("01", "nguyen_ban_dk")
    lgt = np.array([0.0, 2.0])
    assert np.allclose(1 / (1 + np.exp(-np.mean([lgt, -lgt], 0))), 0.5)                            # TB logit 2 hat doi xung -> 0,5
    print("test_p3v3 dat")


if __name__ == "__main__":
    test_all()
