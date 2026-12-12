# KY1 — bảng tự sinh (`ky1.py`, cây VA_i8du)

Kiểm cột: max |PB cột 1 − OOF cột 1| = {'DU/vft4v': '0.0e+00', 'DU/vft4vs1': '0.0e+00', 'DU/vft4vs2': '0.0e+00', 'MULCQG_DU/vft4v': '0.0e+00', 'MULCQG_DU/vft4vs1': '0.0e+00', 'MULCQG_DU/vft4vs2': '0.0e+00'}

**Cổng K1 (đặt trước): tệp `xoa_loi_ky` vi, nền DU, TB 3 nền, đỉnh 1 trong ±0,5 s quanh mối thật = 45.6% (n TB 109.0) ⇒ TRƯỢT**

## Theo mức (DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| da_thao_tac | 91.0 | 72.5% | 77.3% | 82.1% | 73.6% / 69.2% / 74.7% |
| ky | 109.0 | 45.6% | 54.4% | 59.6% | 48.6% / 44.0% / 44.0% |
| thuong | 205.0 | 74.0% | 79.2% | 82.9% | 70.2% / 75.1% / 76.6% |
| vung | 88.0 | 84.5% | 86.4% | 87.5% | 83.0% / 85.2% / 85.2% |

## Theo mức (MULCQG_DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| da_thao_tac | 91.0 | 70.3% | 77.3% | 81.7% | 72.5% / 65.9% / 72.5% |
| ky | 109.0 | 45.6% | 54.4% | 59.6% | 48.6% / 44.0% / 44.0% |
| thuong | 205.0 | 75.3% | 79.8% | 82.9% | 71.2% / 77.1% / 77.6% |
| vung | 88.0 | 84.5% | 87.5% | 88.3% | 83.0% / 85.2% / 85.2% |

## Kỹ: theo kiểu tẩy (DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| tay_aac_128 | 28.0 | 33.3% | 44.0% | 46.4% | 35.7% / 28.6% / 35.7% |
| tay_aac_64 | 28.0 | 50.0% | 56.0% | 60.7% | 50.0% / 50.0% / 50.0% |
| tay_chuan_hoa | 29.0 | 42.5% | 52.9% | 59.8% | 41.4% / 44.8% / 41.4% |
| tay_mp3_96 | 24.0 | 58.3% | 66.7% | 73.6% | 70.8% / 54.2% / 50.0% |

## Kỹ: theo nguồn (DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| celeb | 66.0 | 46.0% | 55.1% | 62.6% | 48.5% / 43.9% / 45.5% |
| vox | 43.0 | 45.0% | 53.5% | 55.0% | 48.8% / 44.2% / 41.9% |

## Theo mức × trạng thái thước cuối A2X + A1R (DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| da_thao_tac / bat_het | 24.7 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| da_thao_tac / bat_mot_phan | 3.3 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| da_thao_tac / sot | 63.0 | 60.3% | 67.2% | 74.1% | 60.7% / 55.6% / 64.6% |
| ky / bat_het | 12.7 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| ky / sot | 96.3 | 38.4% | 48.4% | 54.3% | 40.4% / 36.5% / 38.4% |
| thuong / bat_het | 84.7 | 98.8% | 98.8% | 98.8% | 98.9% / 98.8% / 98.8% |
| thuong / sot | 120.3 | 56.4% | 65.3% | 71.7% | 49.2% / 59.7% / 60.5% |
| vung / bat_het | 48.0 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| vung / sot | 40.0 | 65.8% | 70.0% | 72.5% | 62.5% / 66.7% / 68.3% |

## Kỹ × nguồn × trạng thái (DU)

| nhóm | tệp (TB nền) | đỉnh 1 trúng mối | trong top-2 | trong top-3 | đỉnh 1 trúng, theo nền |
|---|---|---|---|---|---|
| celeb / bat_het | 6.7 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| celeb / sot | 59.3 | 39.9% | 49.9% | 58.3% | 40.4% / 37.3% / 41.9% |
| vox / bat_het | 6.0 | 100.0% | 100.0% | 100.0% | 100.0% / 100.0% / 100.0% |
| vox / sot | 37.0 | 36.0% | 45.9% | 47.7% | 40.5% / 35.1% / 32.4% |

## Tệp kỹ đang sót (DU, cộng 3 nền, n = 289): đỉnh 1 nằm ở đâu

| vị trí đỉnh 1 | tệp | % |
|---|---|---|
| trung_moi | 111 | 38.4% |
| khac | 77 | 26.6% |
| gan_moi_0.5-2s | 73 | 25.3% |
| dau_cuoi_tep | 28 | 9.7% |

logit(đỉnh 1) − logit(ngưỡng b1 0,5 % của fold): trung vị -5.06, p10 -11.18, p90 -1.49; vượt ngưỡng 1.4%. Tại mối (max ±0,5 s): trung vị -8.96, p90 -2.06.
Tách: đỉnh 1 trúng mối n 111 trung vị -3.66; không trúng n 178 trung vị -5.82.
Năng lượng tại đỉnh 1 không trúng (dB so p90 khung tệp, n 178): lặng < −25 3.4% · vừa 51.1% · giữa lời ≥ −10 45.5%; trung vị -10.5 dB.

## Tệp kỹ đang sót (MULCQG_DU, cộng 3 nền, n = 288): đỉnh 1 nằm ở đâu

| vị trí đỉnh 1 | tệp | % |
|---|---|---|
| trung_moi | 110 | 38.2% |
| khac | 77 | 26.7% |
| gan_moi_0.5-2s | 73 | 25.3% |
| dau_cuoi_tep | 28 | 9.7% |

logit(đỉnh 1) − logit(ngưỡng b1 0,5 % của fold): trung vị -5.14, p10 -11.90, p90 -1.53; vượt ngưỡng 1.4%. Tại mối (max ±0,5 s): trung vị -9.17, p90 -2.09.
Tách: đỉnh 1 trúng mối n 110 trung vị -3.78; không trúng n 178 trung vị -5.87.

## Trần (mô tả, không phải cổng)

| nền | seed | mối kỹ | mối kỹ bắt | mối kỹ sót mà đỉnh 1 tệp trúng mối đó | tệp thật vi đặt ngưỡng | tệp thật đỉnh 1 vượt ngưỡng |
|---|---|---|---|---|---|---|
| DU | vft4v | 109 | 15 | 38 | 521 | 3 |
| DU | vft4vs1 | 109 | 13 | 35 | 521 | 2 |
| DU | vft4vs2 | 109 | 10 | 38 | 521 | 2 |
| MULCQG_DU | vft4v | 109 | 16 | 37 | 521 | 3 |
| MULCQG_DU | vft4vs1 | 109 | 13 | 35 | 521 | 2 |
| MULCQG_DU | vft4vs2 | 109 | 10 | 38 | 521 | 3 |

Tệp thật vi (DU, cộng 3 nền) sẽ vượt ngưỡng nếu đỉnh 1 được cộng đúng mức cần cho tệp kỹ sót có đỉnh 1 trúng mối (mức cần = −gap):

| mức cộng (logit) | tệp kỹ sót trúng-hạng-1 qua ngưỡng | tệp thật vi đỉnh 1 qua ngưỡng nếu bị cộng |
|---|---|---|
| p25 = 2.01 | 25% | 2.0% của 1563 |
| p50 = 3.66 | 50% | 5.5% của 1563 |
| p75 = 5.38 | 75% | 13.4% của 1563 |
| p100 = 17.78 | 100% | 86.8% của 1563 |
