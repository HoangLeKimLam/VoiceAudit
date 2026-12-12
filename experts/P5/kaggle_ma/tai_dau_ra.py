# -*- coding: utf-8 -*-
"""Tai TOAN BO dau ra mot kernel Kaggle theo trang (CLI 'kernels output' chi lay mot trang -> thieu tep khi > vai tram tep).
Bo qua tep da co. Dung tai khoan theo KAGGLE_CONFIG_DIR.
  python tai_dau_ra.py <owner/kernel> <thu_muc> [mau_regex]"""
import sys

from kaggle.api.kaggle_api_extended import KaggleApi

k, p = sys.argv[1], sys.argv[2]
pat = sys.argv[3] if len(sys.argv) > 3 else None
api = KaggleApi(); api.authenticate()
tok, n, trang = None, 0, 0
while True:
    files, tok = api.kernels_output(k, p, file_pattern=pat, quiet=True, page_token=tok, page_size=200)
    n += len(files); trang += 1
    print(f"trang {trang}: {len(files)} tep (tong {n})", flush=True)
    if not tok:
        break
