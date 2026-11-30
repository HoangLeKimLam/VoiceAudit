# -*- coding: utf-8 -*-
"""29/11 (CONTEXT #438): bọc `experts/P4/n1116/ft_ben/ft_ben.py hoc` (LoRA bền `bg` của cột ghép) để học fold 5 = TOÀN BỘ dữ liệu.
Bản gốc lưu m_<tag>_f<f>.pt rồi mới tính AUC trên hàng fold f; với fold 5 không còn hàng chấm nên roc_auc_score báo lỗi SAU KHI đã lưu.
Lớp bọc chỉ thay roc_auc_score bằng bản trả NaN khi thiếu một lớp — không đổi gì trong học. Mọi tham số chuyển nguyên cho ft_ben.
  python experts/P4/n1129/cuoi/bg_cuoi.py hoc --cot ghep --tag bg --folds 5     (-> cache/n1116_ft_ben/m_bg_f5.pt)"""
import os
import runpy
import sys

import numpy as np
import sklearn.metrics as SM

_goc = SM.roc_auc_score


def _auc(y, s, *a, **k):
    return _goc(y, s, *a, **k) if len(np.unique(np.asarray(y))) == 2 else float("nan")


SM.roc_auc_score = _auc
FB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "n1116", "ft_ben", "ft_ben.py")
sys.argv[0] = FB
runpy.run_path(FB, run_name="__main__")
