# N1205 xoá vi — bước 1 (h12 đầy đủ, PCA 128) + cổng I3 trên bộ xác nhận mới S3

h12: XLS-R 12 tầng của sản phẩm (fp32 GPU; sản phẩm dùng int8 CPU), gộp như b0, chiếu PCA 128 (giữ 0.819 phương sai; cos / chuẩn trên 1 024 chiều). Khoảng natvi thiếu h12: 0. Kiểm z (công thức sản phẩm) vs xlsr_frames: 40 tệp, corr trung vị 1.0000.

| nhánh | AUC mối / âm | AUC mối không ứng viên / âm | AUC mối / mép ghép | bắt @ 0,5 % tệp | trong đó không ứng viên | bắt @ 1 % | không ứng viên @ 1 % |
|---|---|---|---|---|---|---|---|
| SAU (z) | 0.735 | 0.650 | 0.510 | 24 / 537 (4.5%) | 0 / 166 | 31 (5.8%) | 0 |
| CHONG (z + cột) | 0.855 | 0.626 | 0.708 | 74 / 537 (13.8%) | 0 / 166 | 118 (22.0%) | 0 |
| SAU (h12 PCA 128) | 0.753 | 0.664 | 0.520 | 13 / 537 (2.4%) | 2 / 166 | 20 (3.7%) | 2 |
| CHONG (h12 + cột) | 0.854 | 0.631 | 0.729 | 79 / 537 (14.7%) | 0 / 166 | 91 (16.9%) | 0 |

## I3 — S3 `p4_xacnhan_ngoai` vi (CHỈ CHẤM; 1114 tệp, 22662 khoảng, dương 227 / 382 mối xoá, mép ghép 1067)

| mô hình (TB 5 fold, học natvi) | AUC mối / âm | AUC mối / mép ghép | s3_tay | s3_khop | AUC OOF natvi | I3 (≥ 0,75 và tụt ≤ 0,05) |
|---|---|---|---|---|---|---|
| SAU (z) | 0.710 | 0.580 | 0.740 | 0.677 | 0.735 | TRƯỢT ❌ |
| SAU (h12) | 0.767 | 0.594 | 0.791 | 0.743 | 0.753 | ĐẠT ✅ |

- **I1 (h12)** TRƯỢT ❌; **I2 (h12)** CHONG_H − COLH = +6 ⇒ TRƯỢT ❌
