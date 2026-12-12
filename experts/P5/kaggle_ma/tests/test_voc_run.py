# -*- coding: utf-8 -*-
"""Test ham thuan cua voc_run.py (khong can mo hinh): do tre, can chinh, chon doan, ghep dan cheo.
  .venv/bin/python -m pytest -q experts/P5/kaggle_ma/tests/test_voc_run.py"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import voc_run as V  # noqa: E402


def _tieng(n=48000, seed=0):
    r = np.random.default_rng(seed); y = r.standard_normal(n).astype(np.float32) * 0.01
    for a in (8000, 20000, 33000):
        y[a:a + 6000] += np.sin(np.arange(6000) * 0.05).astype(np.float32) * r.uniform(0.2, 0.5)
    return y


def test_do_tre_va_can():
    y = _tieng()
    for lag in (0, 240, -480):
        v = V.can(y, y, -lag)                       # v tre lag mau so voi y
        got = V.do_tre(y, v)
        assert abs(got - lag) <= 16, (lag, got)
        assert np.allclose(V.can(y, v, got)[2000:-2000], y[2000:-2000], atol=0.3)


def test_chon_doan_trong_vung_co_tieng():
    y = _tieng()
    for s in range(20):
        a, b = V.chon_doan(y, random.Random(s))
        assert 0 <= a < b <= len(y) and (b - a) <= 0.5 * len(y) + 320


def test_ghep_giu_nguyen_ngoai_doan():
    y, v = np.zeros(16000, np.float32), np.ones(16000, np.float32)
    z = V.ghep(y, v, 4000, 8000)
    assert z[:3900].max() == 0 and z[8100:].max() == 0 and np.all(z[4100:7900] == 1)
    assert 0 < z[4000] < 1
