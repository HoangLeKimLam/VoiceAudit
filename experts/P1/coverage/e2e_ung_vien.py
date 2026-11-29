"""Chạy e2e sản phẩm (v6.product.e2e_test, CPU như sản phẩm) với K1 đã vá theo ứng viên (NHAT_KY 2.43 bước 3). Không sửa vaudit/k1.py.
Các cờ còn lại chuyển nguyên cho e2e_test.

  .venv/Scripts/python.exe experts/P1/coverage/e2e_ung_vien.py <uv> --n 60 --n-real 60 --tag _p1_2811_F [--resume]
"""
from __future__ import annotations

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, ROOT]

if __name__ == "__main__":
    from vaudit import k1
    import ung_vien_k1 as U
    uv = sys.argv[1]
    U.ap(uv, k1, "cpu")
    print(f"K1 đã vá theo {uv}", flush=True)
    sys.argv = ["e2e_test"] + sys.argv[2:]
    runpy.run_module("v6.product.e2e_test", run_name="__main__")
