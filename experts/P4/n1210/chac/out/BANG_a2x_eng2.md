## Kết quả (A2X + A1R: hiện hành → cột ghép en 0,2 %)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 57 (3.6%) | 57 (3.6%) | +0.00 | 29 / 21 / 7 | 29 / 21 / 7 |
| en | 1078 | 23 (2.1%) | 13 (1.2%) | -0.93 | 9 / 4 / 0 | 19 / 2 / 2 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 7/52 → 7/52 | 5 / 4 | - | - |
| p4_tepdai_dev_en | - | - | 0/19 → 0/19 | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 1/50 → 1/50 | 0 / 1 |
| p4_that_ngoai_icsi | - | - | 5/100 → 3/100 (**-2**) | 3 / 0 |
| p4_that_ngoai_cven | - | - | 1/150 → 1/150 | 1 / 0 |
| p4_that_ngoai_vlsp | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_vlsp2 | 2/150 → 2/150 | 0 / 2 | - | - |
| p4_that_ngoai_fosd | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_fosd2 | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_yodas2 | 7/135 → 7/135 | 5 / 2 | - | - |
| p4_that_ngoai_cvvi | 0/150 → 0/150 | 0 / 0 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 6/43 | 2 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 1/56 (**-1**) | 1 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 6/43 → 6/43 | 3 / 4 | 2/56 → 2/56 | 1 / 1 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 5/43 | 3 / 3 | 1/56 → 0/56 (**-1**) | 0 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 9/43 → 9/43 | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 3/43 | 2 / 2 | 1/56 → 1/56 | 1 / 0 |
| p4_catlang_B | 0/13 → 0/13 | 0 / 0 | 1/23 → 1/23 | 0 / 1 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 8/252 → 8/252 | 7 / 1 | 9/400 → 3/400 (**-6**) | 2 / 1 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_tepdai_dev_vi | 33/52 → 33/52 | 30/50 → 30/50 | 4/50 → 4/50 | - | - | - |
| p4_tepdai_dev_en | - | - | - | 16/19 → 16/19 | 13/19 → 12/19 | 10/19 → 10/19 |
| p4_vangtruoc | 2/9 → 2/9 | 3/6 → 3/6 | 1/3 → 1/3 | 3/3 → 3/3 | 18/24 → 13/24 | 4/33 → 4/33 |
| p4_suatay_claude | 13/21 → 13/21 | 7/14 → 7/14 | 8/19 → 8/19 | 12/23 → 12/23 | 16/24 → 14/24 | 11/23 → 11/23 |
| p4_suatay_mophong | 11/32 → 11/32 | 11/34 → 11/34 | 0/7 → 0/7 | 27/115 → 22/115 | 27/107 → 22/107 | 4/29 → 4/29 |
| p4_dieukien_kenh:goc | 48/56 → 48/56 | 36/43 → 36/43 | 13/40 → 13/40 | 33/37 → 32/37 | 44/46 → 43/46 | 26/48 → 26/48 |
| p4_dieukien_kenh:amrwb_12 | 40/56 → 40/56 | 29/43 → 29/43 | 8/40 → 8/40 | 34/37 → 34/37 | 39/46 → 38/46 | 12/48 → 12/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 32/56 → 32/56 | 25/43 → 25/43 | 5/40 → 5/40 | 30/37 → 29/37 | 32/46 → 29/46 | 8/48 → 8/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 33/56 → 33/56 | 24/43 → 24/43 | 4/40 → 4/40 | 28/37 → 25/37 | 32/46 → 29/46 | 10/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 40/56 → 40/56 | 34/43 → 34/43 | 6/40 → 6/40 | 32/37 → 32/37 | 40/46 → 39/46 | 14/48 → 14/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 26/56 → 26/56 | 24/43 → 24/43 | 3/40 → 3/40 | 24/37 → 24/37 | 30/46 → 30/46 | 8/48 → 8/48 |
| p4_catlang_B | 9/24 → 9/24 | 7/20 → 7/20 | 5/20 → 5/20 | 0/12 → 0/12 | 12/32 → 10/32 | 1/36 → 1/36 |
| p4_xoakhop_mophong | 8/25 → 8/25 | 11/29 → 11/29 | 2/30 → 2/30 | 43/99 → 36/99 | 32/82 → 27/82 | 3/81 → 3/81 |
| p4_tachkenh | - | - | 48/184 → 48/184 | - | - | 152/392 → 152/392 |

### Tệp thật đổi trạng thái (10 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| − | p4_dieukien_kenh:amrwb_12 | `p4dk_amrwb_12_v6naten_nguyen_ban_0114` | en | 0 | G | 0.9805 / 0.8965 → 0.9805 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| − | p4_dieukien_kenh:app_volte_ghi_cuoc_goi | `p4dk_app_volte_ghi_cuoc_goi_v6naten_nguyen_ban_0114` | en | 0 | G | 0.9721 / 0.8965 → 0.9721 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| − | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0292` | en | 4 | G | 0.9566 / 0.7739 → 0.9566 / 0.8701 | 0.1302 / 0.9980 → 0.1302 / 0.9980 |
| − | p4_tachkenh | `p4tk_amrwb_dtx_v6naten_nguyen_ban_0292` | en | 4 | G | 0.8582 / 0.7739 → 0.8582 / 0.8701 | 0.0112 / 0.9980 → 0.0112 / 0.9980 |
| − | p4_tachkenh | `p4tk_ns1_only_v6naten_nguyen_ban_0125` | en | 4 | G | 0.9653 / 0.7739 → 0.9653 / 0.8701 | 0.9942 / 0.9980 → 0.9942 / 0.9980 |
| − | p4_tachkenh | `p4tk_ns1_only_v6naten_nguyen_ban_0292` | en | 4 | G | 0.9515 / 0.7739 → 0.9515 / 0.8701 | 0.1074 / 0.9980 → 0.1074 / 0.9980 |
| − | p4_tachkenh | `p4tk_ns2_agc_only_v6naten_nguyen_ban_0125` | en | 4 | G | 0.9576 / 0.7739 → 0.9576 / 0.8701 | 0.9801 / 0.9980 → 0.9801 / 0.9980 |
| − | p4_tachkenh | `p4tk_ns2_agc_only_v6naten_nguyen_ban_0292` | en | 4 | G | 0.9107 / 0.7739 → 0.9107 / 0.8701 | 0.0144 / 0.9980 → 0.0144 / 0.9980 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_391300` | en | 4 | G | 0.8119 / 0.7739 → 0.8119 / 0.8701 | 0.0399 / 0.9980 → 0.0399 / 0.9980 |
| − | p4_that_ngoai_icsi | `p4tn_icsi_Bmr005_393700` | en | 4 | G | 0.7849 / 0.7739 → 0.7849 / 0.8701 | 0.0131 / 0.9980 → 0.0131 / 0.9980 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 57/1590 → 57/1590 (+0.00); en 23/1078 → 13/1078 (-0.93)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **QUA**

