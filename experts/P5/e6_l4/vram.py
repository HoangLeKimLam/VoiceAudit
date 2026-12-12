# -*- coding: utf-8 -*-
"""P5 · chay mot script voi TRAN VRAM cung (GPU dung chung voi nguoi khac): vuot tran -> script cua minh bao het bo nho,
khong lan sang phan cua nguoi khac.   P5_VRAM_GB=3 python vram.py <script.py> [tham so ...]"""
import os
import runpy
import sys

import torch

if torch.cuda.is_available():
    gb = float(os.environ.get("P5_VRAM_GB", "3"))
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    print(f"tran VRAM {gb:g} GB tren {torch.cuda.get_device_name(0)}", flush=True)
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
