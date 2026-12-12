# N1205 xoá vi — bước 0 (z = PCA 64 của h12, có sẵn) 

Natvi vi tệp gốc không VSS: 3180 tệp (520 thật), 94584 khoảng giữa từ (k ≥ 2), dương 694, mép ghép 2182; mối xoá 537 (không có khoảng nào khớp: 18; «không ứng viên» 166). Khoảng / giây tệp thật 3.48. OOF 5 fold người nói, nền vft4v, cột `h6w6b2m3_vft4v` / ghép `fbgme3_vft4v`.

Ngưỡng «ngân sách tệp» q: phân vị higher 1 − q của điểm max mỗi tệp thật các fold khác; «bắt» = một khoảng khớp mối vượt ngưỡng fold.

| nhánh | AUC mối / âm | AUC mối không ứng viên / âm | AUC mối / mép ghép | bắt @ 0,5 % tệp | trong đó không ứng viên | bắt @ 1 % | không ứng viên @ 1 % |
|---|---|---|---|---|---|---|---|
| COL | 0.724 | 0.153 | 0.686 | 183 / 537 (34.1%) | 0 / 166 | 232 (43.2%) | 0 |
| COLH | 0.858 | 0.543 | 0.671 | 73 / 537 (13.6%) | 0 / 166 | 88 (16.4%) | 0 |
| SAU (z) | 0.735 | 0.650 | 0.510 | 24 / 537 (4.5%) | 0 / 166 | 31 (5.8%) | 0 |
| CHONG (z + cột) | 0.855 | 0.626 | 0.708 | 74 / 537 (13.8%) | 0 / 166 | 118 (22.0%) | 0 |

## Cổng trung gian (đặt trước, dem/N1205_XOA_KHE.md)

- Kiểm tỉ lệ thước: COL bắt 34.1% @ 0,5 % (kỳ vọng 30–38 %; 10x vi nền 0,347) — ✅
- **I1** SAU AUC mối 0.735 (≥ 0,80), không ứng viên 0.650 (≥ 0,75) ⇒ TRƯỢT ❌
- **I2** CHONG − COLH @ 0,5 %: 74 − 73 = +1 mối (≥ +40) ⇒ TRƯỢT ❌

RTF thêm (CPU, một luồng numpy): gộp đặc trưng z 0.00184; MLP dự đoán 4.7 µs / khoảng × 3.48 khoảng/s = 0.000016. Học 5 fold SAU: 15 s. (Chưa gồm căn chỉnh CTC — xem N1205_XOA_KHE_RTF.md.)
