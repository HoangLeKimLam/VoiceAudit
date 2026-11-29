# -*- coding: utf-8 -*-
"""Test hàm thuần của build.py (không cần mô hình / dữ liệu): python experts/P4/p4_ghep_xoa_v1/tests/test_build.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build as B  # noqa: E402


def test_ghep_cot():
    g = {"a": np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]], np.float16), "b": np.zeros((2, 2), np.float16)}
    x = {"a": np.array([[0.5, 0.4], [0.5, 0.6]], np.float16), "c": np.ones((4, 2), np.float16)}
    d = B.ghep_cot(g, x)
    assert set(d) == {"a"}                                   # chỉ id có ở cả hai
    assert d["a"].shape == (2, 2) and d["a"].dtype == np.float16  # cắt về độ dài ngắn hơn
    assert np.allclose(d["a"][:, 0], [0.1, 0.2], atol=1e-3) and np.allclose(d["a"][:, 1], [0.4, 0.6], atol=1e-3)


def test_kiem_h3():
    ok = {"a": np.zeros((3, 2), np.float16), "b": np.full((1, 2), 0.5, np.float16)}
    assert B.kiem_h3(ok, {"a", "b"}) == []
    assert B.kiem_h3(ok, {"a", "b", "c"})[0].startswith("thieu 1 id")
    assert B.kiem_h3({"a": np.zeros((3, 3), np.float16)}, {"a"})              # sai số cột
    assert B.kiem_h3({"a": np.zeros((3, 2), np.float32)}, {"a"})              # sai kiểu
    assert B.kiem_h3({"a": np.full((3, 2), 1.5, np.float16)}, {"a"})          # ngoài [0, 1]
    assert B.kiem_h3({"a": np.zeros((0, 2), np.float16)}, {"a"})              # rỗng


if __name__ == "__main__":
    test_ghep_cot(); test_kiem_h3(); print("test_build: dat")
