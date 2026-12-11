# -*- coding: utf-8 -*-
"""Hàng 13 · 13-A: S7 / S8 như hang13_s7_0712 (2.157) nhưng HỌC TRÊN MỌI CỬA SỔ của tệp học (không giới hạn 4 / tệp). Huấn duyệt
11/12; NHAT_KY_P1 2.165.

LUẬT CHỐT TRƯỚC (viết trước khi có số): mọi thứ giống hệt 2.157 (dữ liệu, mô hình X2 / X1, gộp nl / min, lưới ngưỡng, S8 = X4 HOẶC S7,
khoá chọn, cổng dev, cảnh báo, thứ tự hoà), chỉ đổi TOI_DA = không giới hạn. Kỳ vọng: thấy nhiều cửa sổ có tiếng động rời rạc hơn.
Qua cổng → hỏi Huấn dựng bộ test ồn mới chưa mở. Trượt → dừng, không nới.
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/hang13_s7b_1112.py  (→ .tmp_v6/results/hang13_0712/CHON_HANG13_S7B.md)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hang13_s7_0712 as S7  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    S7.TOI_DA, S7.TEN_OUT = 10 ** 9, "CHON_HANG13_S7B.md"
    S7.chon()
