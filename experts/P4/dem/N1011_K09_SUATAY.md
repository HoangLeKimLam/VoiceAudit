# N1011 K09_SUATAY — dấu công cụ cắt trong lặng (k09, tự ghi 10/11 23:36)

Ghi chép: lanes/P4/nghien_cuu_1011/k09_suatay.md. Mã: experts/P4/n1011/k09_suatay/dau_cat.py.

# k09_suatay — CỔNG proxy dấu công cụ cắt (tự ghi bởi job)

Ngưỡng DK: phân vị 99,6 % max-cả-tệp trên tệp thật natvi / naten goc KHÔNG VSS fold khác, mỗi cột (như dòng (b)); gộp = max(base xoá, dc ánh xạ sao cho dc một mình dùng s trên tệp thật). catlang_A so với fcombo (không có vft4v ở bộ này); suatay_mophong so với vft4v / vft4vs1.

## s = 0.05% → TRƯỢT (dev xoá Δ +19.6 / +30.6 điểm; nat Δ xấu nhất -4.9; rut_lang vu oan Δ +21.4)

### nền vft4v

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 87.0% | 87.0% | +0.0 |
| nat | en | that | 600 | 1.3% | 1.3% | +0.0 |
| nat | en | thay | 2270 | 21.6% | 21.6% | +0.0 |
| nat | en | xoa | 540 | 25.9% | 24.8% | -1.1 |
| nat | vi | chen | 326 | 58.0% | 58.0% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.4% | +0.4 |
| nat | vi | thay | 1918 | 15.3% | 15.1% | -0.2 |
| nat | vi | xoa | 432 | 24.5% | 19.7% | -4.9 |
| nat_vss | vi | chen | 237 | 70.5% | 70.5% | +0.0 |
| nat_vss | vi | that | 296 | 10.8% | 11.5% | +0.7 |
| nat_vss | vi | thay | 1169 | 23.6% | 23.6% | +0.0 |
| nat_vss | vi | xoa | 318 | 24.8% | 25.2% | +0.3 |
| p4_suatay_mophong | en | chen | 133 | 21.8% | 21.8% | +0.0 |
| p4_suatay_mophong | en | thay | 140 | 20.0% | 20.0% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 2.8% | 25.0% | +22.2 |
| p4_suatay_mophong | vi | chen | 55 | 14.5% | 12.7% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 9.8% | 9.8% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 7.7% | 61.5% | +53.8 |

### nền vft4vs1

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 79.2% | 79.2% | +0.0 |
| nat | en | that | 600 | 1.2% | 1.2% | +0.0 |
| nat | en | thay | 2270 | 19.9% | 19.8% | -0.1 |
| nat | en | xoa | 540 | 35.6% | 33.7% | -1.9 |
| nat | vi | chen | 326 | 58.6% | 58.6% | +0.0 |
| nat | vi | that | 504 | 1.4% | 1.8% | +0.4 |
| nat | vi | thay | 1918 | 14.7% | 14.6% | -0.1 |
| nat | vi | xoa | 432 | 19.7% | 15.3% | -4.4 |
| nat_vss | vi | chen | 237 | 71.7% | 71.7% | +0.0 |
| nat_vss | vi | that | 296 | 10.1% | 10.8% | +0.7 |
| nat_vss | vi | thay | 1169 | 22.9% | 22.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 17.3% | 17.9% | +0.6 |
| p4_suatay_mophong | en | chen | 133 | 17.3% | 16.5% | -0.8 |
| p4_suatay_mophong | en | thay | 140 | 17.1% | 17.1% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 8.3% | 30.6% | +22.2 |
| p4_suatay_mophong | vi | chen | 55 | 16.4% | 14.5% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 15.7% | 15.7% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 23.1% | 53.8% | +30.8 |

### nền fcombo

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 78.5% | 78.5% | +0.0 |
| nat | en | that | 600 | 1.5% | 1.3% | -0.2 |
| nat | en | thay | 2270 | 20.2% | 20.1% | -0.1 |
| nat | en | xoa | 540 | 25.2% | 19.6% | -5.6 |
| nat | vi | chen | 326 | 49.4% | 49.4% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.6% | +0.6 |
| nat | vi | thay | 1918 | 13.0% | 12.9% | -0.1 |
| nat | vi | xoa | 432 | 28.0% | 20.8% | -7.2 |
| nat_vss | vi | chen | 237 | 58.6% | 58.6% | +0.0 |
| nat_vss | vi | that | 296 | 7.1% | 8.1% | +1.0 |
| nat_vss | vi | thay | 1169 | 17.9% | 17.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 22.3% | 23.0% | +0.6 |
| p4_catlang_A_S1 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S1 | en | thay | 6 | 66.7% | 66.7% | +0.0 |
| p4_catlang_A_S1 | en | xoa | 18 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S1 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S1 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S1 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | en | chen | 10 | 30.0% | 30.0% | +0.0 |
| p4_catlang_A_S2 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | en | xoa | 18 | 11.1% | 44.4% | +33.3 |
| p4_catlang_A_S2 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | vi | xoa | 10 | 0.0% | 40.0% | +40.0 |
| p4_catlang_A_S3 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S3 | en | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | en | xoa | 18 | 0.0% | 38.9% | +38.9 |
| p4_catlang_A_S3 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S3 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | vi | xoa | 10 | 0.0% | 50.0% | +50.0 |
| p4_catlang_A_S4 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S4 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S4 | en | xoa | 18 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S4 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_rut_lang | en | that | 39 | 0.0% | 15.4% | +15.4 |
| p4_catlang_A_rut_lang | vi | that | 17 | 0.0% | 35.3% | +35.3 |

## s = 0.10% → TRƯỢT (dev xoá Δ +21.4 / +30.6 điểm; nat Δ xấu nhất -4.9; rut_lang vu oan Δ +26.8)

### nền vft4v

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 87.0% | 87.0% | +0.0 |
| nat | en | that | 600 | 1.3% | 1.3% | +0.0 |
| nat | en | thay | 2270 | 21.6% | 21.6% | +0.0 |
| nat | en | xoa | 540 | 25.9% | 24.3% | -1.7 |
| nat | vi | chen | 326 | 58.0% | 58.0% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.4% | +0.4 |
| nat | vi | thay | 1918 | 15.3% | 15.1% | -0.2 |
| nat | vi | xoa | 432 | 24.5% | 19.7% | -4.9 |
| nat_vss | vi | chen | 237 | 70.5% | 70.5% | +0.0 |
| nat_vss | vi | that | 296 | 10.8% | 11.5% | +0.7 |
| nat_vss | vi | thay | 1169 | 23.6% | 23.6% | +0.0 |
| nat_vss | vi | xoa | 318 | 24.8% | 25.2% | +0.3 |
| p4_suatay_mophong | en | chen | 133 | 21.8% | 21.8% | +0.0 |
| p4_suatay_mophong | en | thay | 140 | 20.0% | 20.0% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 2.8% | 25.0% | +22.2 |
| p4_suatay_mophong | vi | chen | 55 | 14.5% | 12.7% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 9.8% | 9.8% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 7.7% | 61.5% | +53.8 |

### nền vft4vs1

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 79.2% | 79.2% | +0.0 |
| nat | en | that | 600 | 1.2% | 1.2% | +0.0 |
| nat | en | thay | 2270 | 19.9% | 19.8% | -0.1 |
| nat | en | xoa | 540 | 35.6% | 33.1% | -2.4 |
| nat | vi | chen | 326 | 58.6% | 58.6% | +0.0 |
| nat | vi | that | 504 | 1.4% | 1.8% | +0.4 |
| nat | vi | thay | 1918 | 14.7% | 14.6% | -0.1 |
| nat | vi | xoa | 432 | 19.7% | 15.3% | -4.4 |
| nat_vss | vi | chen | 237 | 71.7% | 71.7% | +0.0 |
| nat_vss | vi | that | 296 | 10.1% | 10.8% | +0.7 |
| nat_vss | vi | thay | 1169 | 22.9% | 22.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 17.3% | 17.9% | +0.6 |
| p4_suatay_mophong | en | chen | 133 | 17.3% | 16.5% | -0.8 |
| p4_suatay_mophong | en | thay | 140 | 17.1% | 17.1% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 8.3% | 30.6% | +22.2 |
| p4_suatay_mophong | vi | chen | 55 | 16.4% | 14.5% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 15.7% | 15.7% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 23.1% | 53.8% | +30.8 |

### nền fcombo

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 78.5% | 78.5% | +0.0 |
| nat | en | that | 600 | 1.5% | 1.3% | -0.2 |
| nat | en | thay | 2270 | 20.2% | 20.1% | -0.1 |
| nat | en | xoa | 540 | 25.2% | 19.4% | -5.7 |
| nat | vi | chen | 326 | 49.4% | 49.4% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.6% | +0.6 |
| nat | vi | thay | 1918 | 13.0% | 12.9% | -0.1 |
| nat | vi | xoa | 432 | 28.0% | 20.8% | -7.2 |
| nat_vss | vi | chen | 237 | 58.6% | 58.6% | +0.0 |
| nat_vss | vi | that | 296 | 7.1% | 8.1% | +1.0 |
| nat_vss | vi | thay | 1169 | 17.9% | 17.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 22.3% | 23.0% | +0.6 |
| p4_catlang_A_S1 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S1 | en | thay | 6 | 66.7% | 66.7% | +0.0 |
| p4_catlang_A_S1 | en | xoa | 18 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S1 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S1 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S1 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | en | chen | 10 | 30.0% | 30.0% | +0.0 |
| p4_catlang_A_S2 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | en | xoa | 18 | 11.1% | 44.4% | +33.3 |
| p4_catlang_A_S2 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | vi | xoa | 10 | 0.0% | 50.0% | +50.0 |
| p4_catlang_A_S3 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S3 | en | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | en | xoa | 18 | 0.0% | 38.9% | +38.9 |
| p4_catlang_A_S3 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S3 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | vi | xoa | 10 | 0.0% | 60.0% | +60.0 |
| p4_catlang_A_S4 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S4 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S4 | en | xoa | 18 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S4 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_rut_lang | en | that | 39 | 0.0% | 17.9% | +17.9 |
| p4_catlang_A_rut_lang | vi | that | 17 | 0.0% | 47.1% | +47.1 |

## s = 0.20% → TRƯỢT (dev xoá Δ +22.3 / +30.6 điểm; nat Δ xấu nhất -4.9; rut_lang vu oan Δ +28.6)

### nền vft4v

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 87.0% | 87.0% | +0.0 |
| nat | en | that | 600 | 1.3% | 1.2% | -0.2 |
| nat | en | thay | 2270 | 21.6% | 21.6% | +0.0 |
| nat | en | xoa | 540 | 25.9% | 24.1% | -1.9 |
| nat | vi | chen | 326 | 58.0% | 58.0% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.4% | +0.4 |
| nat | vi | thay | 1918 | 15.3% | 15.1% | -0.2 |
| nat | vi | xoa | 432 | 24.5% | 19.7% | -4.9 |
| nat_vss | vi | chen | 237 | 70.5% | 70.5% | +0.0 |
| nat_vss | vi | that | 296 | 10.8% | 11.5% | +0.7 |
| nat_vss | vi | thay | 1169 | 23.6% | 23.6% | +0.0 |
| nat_vss | vi | xoa | 318 | 24.8% | 25.2% | +0.3 |
| p4_suatay_mophong | en | chen | 133 | 21.8% | 21.8% | +0.0 |
| p4_suatay_mophong | en | thay | 140 | 20.0% | 20.0% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 2.8% | 25.0% | +22.2 |
| p4_suatay_mophong | vi | chen | 55 | 14.5% | 12.7% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 9.8% | 9.8% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 7.7% | 61.5% | +53.8 |

### nền vft4vs1

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 79.2% | 79.2% | +0.0 |
| nat | en | that | 600 | 1.2% | 1.2% | +0.0 |
| nat | en | thay | 2270 | 19.9% | 19.8% | -0.1 |
| nat | en | xoa | 540 | 35.6% | 32.4% | -3.1 |
| nat | vi | chen | 326 | 58.6% | 58.6% | +0.0 |
| nat | vi | that | 504 | 1.4% | 1.8% | +0.4 |
| nat | vi | thay | 1918 | 14.7% | 14.6% | -0.1 |
| nat | vi | xoa | 432 | 19.7% | 15.3% | -4.4 |
| nat_vss | vi | chen | 237 | 71.7% | 71.7% | +0.0 |
| nat_vss | vi | that | 296 | 10.1% | 10.8% | +0.7 |
| nat_vss | vi | thay | 1169 | 22.9% | 22.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 17.3% | 17.9% | +0.6 |
| p4_suatay_mophong | en | chen | 133 | 17.3% | 16.5% | -0.8 |
| p4_suatay_mophong | en | thay | 140 | 17.1% | 17.1% | +0.0 |
| p4_suatay_mophong | en | xoa | 36 | 8.3% | 27.8% | +19.4 |
| p4_suatay_mophong | vi | chen | 55 | 16.4% | 14.5% | -1.8 |
| p4_suatay_mophong | vi | thay | 51 | 15.7% | 15.7% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 23.1% | 53.8% | +30.8 |

### nền fcombo

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 78.5% | 78.5% | +0.0 |
| nat | en | that | 600 | 1.5% | 1.2% | -0.3 |
| nat | en | thay | 2270 | 20.2% | 20.1% | -0.1 |
| nat | en | xoa | 540 | 25.2% | 18.3% | -6.9 |
| nat | vi | chen | 326 | 49.4% | 49.4% | +0.0 |
| nat | vi | that | 504 | 1.0% | 1.6% | +0.6 |
| nat | vi | thay | 1918 | 13.0% | 12.9% | -0.1 |
| nat | vi | xoa | 432 | 28.0% | 20.8% | -7.2 |
| nat_vss | vi | chen | 237 | 58.6% | 58.6% | +0.0 |
| nat_vss | vi | that | 296 | 7.1% | 8.1% | +1.0 |
| nat_vss | vi | thay | 1169 | 17.9% | 17.9% | +0.0 |
| nat_vss | vi | xoa | 318 | 22.3% | 23.0% | +0.6 |
| p4_catlang_A_S1 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S1 | en | thay | 6 | 66.7% | 66.7% | +0.0 |
| p4_catlang_A_S1 | en | xoa | 18 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S1 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S1 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S1 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | en | chen | 10 | 30.0% | 30.0% | +0.0 |
| p4_catlang_A_S2 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | en | xoa | 18 | 11.1% | 50.0% | +38.9 |
| p4_catlang_A_S2 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | vi | xoa | 10 | 0.0% | 50.0% | +50.0 |
| p4_catlang_A_S3 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S3 | en | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | en | xoa | 18 | 0.0% | 38.9% | +38.9 |
| p4_catlang_A_S3 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S3 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S3 | vi | xoa | 10 | 0.0% | 60.0% | +60.0 |
| p4_catlang_A_S4 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S4 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S4 | en | xoa | 18 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | thay | 6 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S4 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_rut_lang | en | that | 39 | 0.0% | 17.9% | +17.9 |
| p4_catlang_A_rut_lang | vi | that | 17 | 0.0% | 52.9% | +52.9 |

**TRƯỢT mọi s — dừng chuỗi, không xếp job chấm.**

## Hướng B — verify + đặc trưng dấu cắt (tự ghi 11/11 01:46)

# k09 — cổng chính thức `ghep_thu` @ 0,4 % (tự ghi)

| nền | dòng | vu oan base → gộp | 7a base → gộp | 7b base → gộp |
|---|---|---|---|---|
| vft4v | vi | 6 → 8 | 0.698 → 0.695 | 0.347 → 0.306 |
| vft4v | en | thô 0 → 0 · xử lý 8 → 10 | 0.853 → 0.854 | 0.368 → 0.392 |
| vft4vs1 | vi | 8 → 7 | 0.698 → 0.687 | 0.285 → 0.292 |
| vft4vs1 | en | thô 0 → 0 · xử lý 8 → 8 | 0.836 → 0.842 | 0.455 → 0.422 |

Δ TB 2 seed: vi 7a -0.0070 / 7b -0.0170; en 7a +0.0035 / 7b -0.0045

**TRƯỢT cổng chính thức**

# k09 hướng B — verify + đặc trưng dấu cắt (DK proxy dev, ngưỡng tệp thật không VSS fold khác 0,4 %/cột, tự ghi)

## k09_suatay_vdc vs vft4v: dev xoá Δ +8.9 (catlang_A vs fcombo) / +0.0 (suatay_mophong) điểm; nat Δ xấu nhất -2.8; rut_lang vu oan Δ +12.5

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 87.0% | 85.5% | -1.5 |
| nat | en | that | 600 | 1.3% | 1.7% | +0.3 |
| nat | en | thay | 2270 | 21.6% | 21.5% | -0.1 |
| nat | en | xoa | 540 | 25.9% | 26.7% | +0.7 |
| nat | vi | chen | 326 | 58.0% | 57.7% | -0.3 |
| nat | vi | that | 504 | 1.0% | 1.2% | +0.2 |
| nat | vi | thay | 1918 | 15.3% | 15.2% | -0.2 |
| nat | vi | xoa | 432 | 24.5% | 21.8% | -2.8 |
| nat_vss | vi | chen | 237 | 70.5% | 70.5% | +0.0 |
| nat_vss | vi | that | 296 | 10.8% | 9.8% | -1.0 |
| nat_vss | vi | thay | 1169 | 23.6% | 22.2% | -1.4 |
| nat_vss | vi | xoa | 318 | 24.8% | 17.6% | -7.2 |
| p4_catlang_A_S1 | en | chen | 10 | 20.0% | 30.0% | +10.0 |
| p4_catlang_A_S1 | en | thay | 6 | 66.7% | 66.7% | +0.0 |
| p4_catlang_A_S1 | en | xoa | 18 | 16.7% | 16.7% | +0.0 |
| p4_catlang_A_S1 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S1 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S1 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | en | chen | 10 | 30.0% | 50.0% | +20.0 |
| p4_catlang_A_S2 | en | thay | 6 | 33.3% | 50.0% | +16.7 |
| p4_catlang_A_S2 | en | xoa | 18 | 11.1% | 22.2% | +11.1 |
| p4_catlang_A_S2 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | vi | xoa | 10 | 0.0% | 30.0% | +30.0 |
| p4_catlang_A_S3 | en | chen | 10 | 20.0% | 30.0% | +10.0 |
| p4_catlang_A_S3 | en | thay | 6 | 16.7% | 66.7% | +50.0 |
| p4_catlang_A_S3 | en | xoa | 18 | 0.0% | 11.1% | +11.1 |
| p4_catlang_A_S3 | vi | chen | 5 | 0.0% | 20.0% | +20.0 |
| p4_catlang_A_S3 | vi | thay | 6 | 16.7% | 33.3% | +16.7 |
| p4_catlang_A_S3 | vi | xoa | 10 | 0.0% | 30.0% | +30.0 |
| p4_catlang_A_S4 | en | chen | 10 | 20.0% | 20.0% | +0.0 |
| p4_catlang_A_S4 | en | thay | 6 | 33.3% | 50.0% | +16.7 |
| p4_catlang_A_S4 | en | xoa | 18 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | thay | 6 | 16.7% | 33.3% | +16.7 |
| p4_catlang_A_S4 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_rut_lang | en | that | 39 | 0.0% | 15.4% | +15.4 |
| p4_catlang_A_rut_lang | vi | that | 17 | 0.0% | 5.9% | +5.9 |
| p4_suatay_mophong | en | chen | 133 | 21.8% | 24.8% | +3.0 |
| p4_suatay_mophong | en | thay | 140 | 20.0% | 23.6% | +3.6 |
| p4_suatay_mophong | en | xoa | 36 | 2.8% | 2.8% | +0.0 |
| p4_suatay_mophong | vi | chen | 55 | 14.5% | 18.2% | +3.6 |
| p4_suatay_mophong | vi | thay | 51 | 9.8% | 9.8% | +0.0 |
| p4_suatay_mophong | vi | xoa | 13 | 7.7% | 7.7% | +0.0 |

## k09_suatay_vdcs1 vs vft4vs1: dev xoá Δ +8.0 (catlang_A vs fcombo) / -4.1 (suatay_mophong) điểm; nat Δ xấu nhất -4.1; rut_lang vu oan Δ +8.9

| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |
|---|---|---|---|---|---|---|
| nat | en | chen | 400 | 79.2% | 79.5% | +0.2 |
| nat | en | that | 600 | 1.2% | 1.2% | +0.0 |
| nat | en | thay | 2270 | 19.9% | 20.1% | +0.2 |
| nat | en | xoa | 540 | 35.6% | 31.5% | -4.1 |
| nat | vi | chen | 326 | 58.6% | 57.1% | -1.5 |
| nat | vi | that | 504 | 1.4% | 1.0% | -0.4 |
| nat | vi | thay | 1918 | 14.7% | 14.3% | -0.4 |
| nat | vi | xoa | 432 | 19.7% | 19.9% | +0.2 |
| nat_vss | vi | chen | 237 | 71.7% | 70.0% | -1.7 |
| nat_vss | vi | that | 296 | 10.1% | 9.5% | -0.7 |
| nat_vss | vi | thay | 1169 | 22.9% | 22.8% | -0.1 |
| nat_vss | vi | xoa | 318 | 17.3% | 15.7% | -1.6 |
| p4_catlang_A_S1 | en | chen | 10 | 20.0% | 30.0% | +10.0 |
| p4_catlang_A_S1 | en | thay | 6 | 66.7% | 33.3% | -33.3 |
| p4_catlang_A_S1 | en | xoa | 18 | 16.7% | 22.2% | +5.6 |
| p4_catlang_A_S1 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S1 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S1 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S2 | en | chen | 10 | 30.0% | 30.0% | +0.0 |
| p4_catlang_A_S2 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | en | xoa | 18 | 11.1% | 27.8% | +16.7 |
| p4_catlang_A_S2 | vi | chen | 5 | 0.0% | 20.0% | +20.0 |
| p4_catlang_A_S2 | vi | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S2 | vi | xoa | 10 | 0.0% | 10.0% | +10.0 |
| p4_catlang_A_S3 | en | chen | 10 | 20.0% | 30.0% | +10.0 |
| p4_catlang_A_S3 | en | thay | 6 | 16.7% | 33.3% | +16.7 |
| p4_catlang_A_S3 | en | xoa | 18 | 0.0% | 11.1% | +11.1 |
| p4_catlang_A_S3 | vi | chen | 5 | 0.0% | 20.0% | +20.0 |
| p4_catlang_A_S3 | vi | thay | 6 | 16.7% | 33.3% | +16.7 |
| p4_catlang_A_S3 | vi | xoa | 10 | 0.0% | 10.0% | +10.0 |
| p4_catlang_A_S4 | en | chen | 10 | 20.0% | 30.0% | +10.0 |
| p4_catlang_A_S4 | en | thay | 6 | 33.3% | 33.3% | +0.0 |
| p4_catlang_A_S4 | en | xoa | 18 | 0.0% | 5.6% | +5.6 |
| p4_catlang_A_S4 | vi | chen | 5 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_S4 | vi | thay | 6 | 16.7% | 33.3% | +16.7 |
| p4_catlang_A_S4 | vi | xoa | 10 | 0.0% | 0.0% | +0.0 |
| p4_catlang_A_rut_lang | en | that | 39 | 0.0% | 10.3% | +10.3 |
| p4_catlang_A_rut_lang | vi | that | 17 | 0.0% | 5.9% | +5.9 |
| p4_suatay_mophong | en | chen | 133 | 17.3% | 16.5% | -0.8 |
| p4_suatay_mophong | en | thay | 140 | 17.1% | 16.4% | -0.7 |
| p4_suatay_mophong | en | xoa | 36 | 8.3% | 8.3% | +0.0 |
| p4_suatay_mophong | vi | chen | 55 | 16.4% | 21.8% | +5.5 |
| p4_suatay_mophong | vi | thay | 51 | 15.7% | 13.7% | -2.0 |
| p4_suatay_mophong | vi | xoa | 13 | 23.1% | 7.7% | -15.4 |

**Cổng proxy B (khoá trước: TB dev xoá ≥ +5 điểm, nat ghép / xoá Δ ≥ −0,5, rut_lang ≤ +10, mọi seed): TRƯỢT**
