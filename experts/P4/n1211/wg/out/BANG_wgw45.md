## Kết quả (nền hiện hành (wgnen) → W45)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 104 (6.5%) | 105 (6.6%) | +0.06 | 32 / 61 / 12 | 31 / 61 / 12 |
| en | 1078 | 55 (5.1%) | 55 (5.1%) | +0.00 | 26 / 21 / 8 | 26 / 21 / 8 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 16/52 → 16/52 | 7 / 13 | - | - |
| p4_tepdai_dev_en | - | - | 0/19 → 0/19 | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 2/50 → 2/50 | 1 / 1 |
| p4_that_ngoai_icsi | - | - | 5/100 → 5/100 | 5 / 0 |
| p4_that_ngoai_cven | - | - | 1/150 → 1/150 | 1 / 0 |
| p4_that_ngoai_vlsp | 3/150 → 3/150 | 0 / 3 | - | - |
| p4_that_ngoai_vlsp2 | 5/150 → 5/150 | 0 / 5 | - | - |
| p4_that_ngoai_fosd | 6/150 → 6/150 | 0 / 6 | - | - |
| p4_that_ngoai_fosd2 | 8/150 → 8/150 | 0 / 8 | - | - |
| p4_that_ngoai_yodas2 | 14/135 → 14/135 | 10 / 7 | - | - |
| p4_that_ngoai_cvvi | 4/150 → 4/150 | 0 / 4 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 7/43 → 7/43 | 2 / 5 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 2/56 | 2 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 6/43 → 6/43 | 3 / 4 | 3/56 → 3/56 | 3 / 2 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 5/43 | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 9/43 → 9/43 | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 4/43 (**+1**) | 3 / 2 | 6/56 → 6/56 | 5 / 3 |
| p4_catlang_B | 4/13 → 4/13 | 0 / 4 | 15/23 → 15/23 | 0 / 15 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 10/252 → 10/252 | 7 / 3 | 20/400 → 20/400 | 16 / 8 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_tepdai_dev_vi | 34/52 → 37/52 | 29/50 → 30/50 | 13/50 → 13/50 | - | - | - |
| p4_tepdai_dev_en | - | - | - | 16/19 → 16/19 | 13/19 → 13/19 | 10/19 → 10/19 |
| p4_vangtruoc | 2/9 → 2/9 | 3/6 → 3/6 | 0/3 → 0/3 | 3/3 → 3/3 | 18/24 → 18/24 | 4/33 → 4/33 |
| p4_suatay_claude | 14/21 → 14/21 | 7/14 → 7/14 | 10/19 → 10/19 | 17/23 → 17/23 | 20/24 → 20/24 | 15/23 → 15/23 |
| p4_suatay_mophong | 12/32 → 14/32 | 13/34 → 14/34 | 2/7 → 2/7 | 60/115 → 61/115 | 61/107 → 61/107 | 16/29 → 16/29 |
| p4_dieukien_kenh:goc | 48/56 → 48/56 | 37/43 → 37/43 | 18/40 → 18/40 | 34/37 → 34/37 | 44/46 → 44/46 | 29/48 → 29/48 |
| p4_dieukien_kenh:amrwb_12 | 40/56 → 41/56 | 29/43 → 29/43 | 8/40 → 8/40 | 34/37 → 34/37 | 39/46 → 39/46 | 12/48 → 12/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 32/56 → 33/56 | 25/43 → 25/43 | 5/40 → 5/40 | 30/37 → 30/37 | 32/46 → 32/46 | 8/48 → 8/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 33/56 → 33/56 | 24/43 → 25/43 | 4/40 → 4/40 | 28/37 → 28/37 | 32/46 → 32/46 | 10/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 40/56 → 41/56 | 33/43 → 33/43 | 6/40 → 6/40 | 32/37 → 32/37 | 40/46 → 40/46 | 14/48 → 14/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 26/56 → 28/56 | 24/43 → 26/43 | 3/40 → 3/40 | 24/37 → 24/37 | 30/46 → 30/46 | 8/48 → 8/48 |
| p4_catlang_B | 14/24 → 14/24 | 8/20 → 9/20 | 18/20 → 18/20 | 7/12 → 7/12 | 20/32 → 20/32 | 20/36 → 20/36 |
| p4_xoakhop_mophong | 10/25 → 10/25 | 12/29 → 12/29 | 17/30 → 17/30 | 70/99 → 70/99 | 55/82 → 54/82 | 45/81 → 45/81 |
| p4_tachkenh | - | - | 49/184 → 49/184 | - | - | 183/392 → 183/392 |

### Tệp thật đổi trạng thái (1 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6nat_nguyen_ban_0114` | vi | 4 | G | 0.8361 / 0.9912 → 0.8361 / 0.9912 | 0.0364 / 0.9814 → 0.0364 / 0.9814 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 104/1590 → 105/1590 (+0.06); en 55/1078 → 55/1078 (+0.00)
- không bộ nào thêm ≥ 3 tệp thật bị báo: không có
- ⇒ 6b (#480): **QUA**

