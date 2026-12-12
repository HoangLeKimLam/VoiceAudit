## Kết quả (MULCQG + A2X → + LEN (vi LEN7V-R1, en LEN2) = nền hiện hành)

Số tệp thật bị báo (có dòng 03) = cột «vu oan» của harness, cùng luật đếm với `tt_rows_w6b2m3lt0` (bộ thường chỉ fold 1–4, bộ điều kiện kênh đủ fold). Kênh = loại dòng 03 sinh ra (`via` của `decode_file`): G = ghép, X = xoá.

### Tổng theo ngôn ngữ

| ngôn ngữ | tệp thật | báo CU | báo DU | Δ (điểm %) | DU: chỉ G / chỉ X / cả hai | CU: chỉ G / chỉ X / cả hai |
|---|---|---|---|---|---|---|
| vi | 1590 | 62 (3.9%) | 104 (6.5%) | +2.64 | 31 / 61 / 12 | 29 / 26 / 7 |
| en | 1078 | 23 (2.1%) | 55 (5.1%) | +2.97 | 26 / 21 / 8 | 19 / 2 / 2 |

### Theo bộ: tệp thật bị báo CU → DU (DU tách G / X)

| bộ | vi CU → DU | vi DU G / X | en CU → DU | en DU G / X |
|---|---|---|---|---|
| p4_tepdai_dev_vi | 7/52 → 16/52 (**+9**) | 7 / 13 | - | - |
| p4_tepdai_dev_en | - | - | 0/19 → 0/19 | 0 / 0 |
| p4_vangtruoc | 0/13 → 0/13 | 0 / 0 | 1/50 → 2/50 (**+1**) | 1 / 1 |
| p4_that_ngoai_icsi | - | - | 5/100 → 5/100 | 5 / 0 |
| p4_that_ngoai_cven | - | - | 1/150 → 1/150 | 1 / 0 |
| p4_that_ngoai_vlsp | 1/150 → 3/150 (**+2**) | 0 / 3 | - | - |
| p4_that_ngoai_vlsp2 | 2/150 → 5/150 (**+3**) | 0 / 5 | - | - |
| p4_that_ngoai_fosd | 0/150 → 6/150 (**+6**) | 0 / 6 | - | - |
| p4_that_ngoai_fosd2 | 0/150 → 8/150 (**+8**) | 0 / 8 | - | - |
| p4_that_ngoai_yodas2 | 7/135 → 14/135 (**+7**) | 10 / 7 | - | - |
| p4_that_ngoai_cvvi | 0/150 → 4/150 (**+4**) | 0 / 4 | - | - |
| p4_that_ngoai_datahive | 0/117 → 0/117 | 0 / 0 | - | - |
| p4_suatay_claude | - | - | - | - |
| p4_suatay_mophong | - | - | - | - |
| p4_dieukien_kenh | - | - | - | - |
| p4_dieukien_kenh:goc | 6/43 → 7/43 (**+1**) | 2 / 5 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:amrwb_12 | 4/43 → 4/43 | 3 / 2 | 2/56 → 2/56 | 2 / 0 |
| p4_dieukien_kenh:app_goi_ghi_lai | 6/43 → 6/43 | 3 / 4 | 2/56 → 3/56 (**+1**) | 3 / 2 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 5/43 → 5/43 | 3 / 3 | 1/56 → 1/56 | 1 / 0 |
| p4_dieukien_kenh:app_whatsapp_telegram | 9/43 → 9/43 | 6 / 4 | 0/56 → 0/56 | 0 / 0 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 3/43 → 3/43 | 2 / 2 | 1/56 → 6/56 (**+5**) | 5 / 3 |
| p4_catlang_B | 4/13 → 4/13 | 0 / 4 | 1/23 → 15/23 (**+14**) | 0 / 15 |
| p4_xoakhop_mophong | - | - | - | - |
| p4_tachkenh | 8/252 → 10/252 (**+2**) | 7 / 3 | 9/400 → 20/400 (**+11**) | 16 / 8 |

### Bắt trên tệp sửa của bộ thực tế (thay / chèn / xoá), CU → DU

| bộ | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |
|---|---|---|---|---|---|---|
| p4_tepdai_dev_vi | 34/52 → 34/52 | 29/50 → 29/50 | 13/50 → 13/50 | - | - | - |
| p4_tepdai_dev_en | - | - | - | 16/19 → 16/19 | 13/19 → 13/19 | 10/19 → 10/19 |
| p4_vangtruoc | 2/9 → 2/9 | 3/6 → 3/6 | 0/3 → 0/3 | 3/3 → 3/3 | 18/24 → 18/24 | 4/33 → 4/33 |
| p4_suatay_claude | 13/21 → 14/21 | 7/14 → 7/14 | 10/19 → 10/19 | 12/23 → 17/23 | 16/24 → 20/24 | 11/23 → 15/23 |
| p4_suatay_mophong | 10/32 → 12/32 | 11/34 → 13/34 | 2/7 → 2/7 | 27/115 → 60/115 | 27/107 → 61/107 | 4/29 → 16/29 |
| p4_dieukien_kenh:goc | 48/56 → 48/56 | 36/43 → 37/43 | 13/40 → 18/40 | 33/37 → 34/37 | 44/46 → 44/46 | 26/48 → 29/48 |
| p4_dieukien_kenh:amrwb_12 | 40/56 → 40/56 | 29/43 → 29/43 | 8/40 → 8/40 | 34/37 → 34/37 | 39/46 → 39/46 | 12/48 → 12/48 |
| p4_dieukien_kenh:app_goi_ghi_lai | 32/56 → 32/56 | 25/43 → 25/43 | 5/40 → 5/40 | 30/37 → 30/37 | 32/46 → 32/46 | 8/48 → 8/48 |
| p4_dieukien_kenh:app_volte_ghi_cuoc_goi | 33/56 → 33/56 | 24/43 → 24/43 | 4/40 → 4/40 | 28/37 → 28/37 | 32/46 → 32/46 | 10/48 → 10/48 |
| p4_dieukien_kenh:app_whatsapp_telegram | 40/56 → 40/56 | 33/43 → 33/43 | 6/40 → 6/40 | 32/37 → 32/37 | 40/46 → 40/46 | 14/48 → 14/48 |
| p4_dieukien_kenh:app_zalo_tin_nhan | 26/56 → 26/56 | 24/43 → 24/43 | 3/40 → 3/40 | 24/37 → 24/37 | 30/46 → 30/46 | 8/48 → 8/48 |
| p4_catlang_B | 9/24 → 14/24 | 7/20 → 8/20 | 17/20 → 18/20 | 0/12 → 7/12 | 12/32 → 20/32 | 1/36 → 20/36 |
| p4_xoakhop_mophong | 8/25 → 10/25 | 11/29 → 12/29 | 10/30 → 17/30 | 43/99 → 70/99 | 33/82 → 55/82 | 3/81 → 45/81 |
| p4_tachkenh | - | - | 49/184 → 49/184 | - | - | 152/392 → 183/392 |

### Tệp thật đổi trạng thái (74 tệp; + = DU mới báo, − = DU hết báo)

| | bộ | tệp | lg | fold | kênh DU | max G / ngưỡng: CU → DU | max X / ngưỡng: CU → DU |
|---|---|---|---|---|---|---|---|
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0005` | en | 3 | X | 0.7217 / 0.9707 → 0.7217 / 0.9707 | 0.0215 / 0.9980 → 0.0215 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0064` | en | 3 | X | 0.0468 / 0.9707 → 0.0468 / 0.9707 | 0.9870 / 0.9980 → 0.9870 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0065` | en | 3 | X | 0.0875 / 0.9707 → 0.0875 / 0.9707 | 0.8977 / 0.9980 → 0.8977 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0201` | en | 1 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.9284 / 0.9995 → 0.9284 / 0.9995 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0363` | en | 1 | X | 0.0148 / 0.9707 → 0.0148 / 0.9707 | 0.0423 / 0.9995 → 0.0423 / 0.9995 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0415` | en | 2 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.9919 / 0.9937 → 0.9919 / 0.9937 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0421` | en | 2 | X | 0.0027 / 0.9707 → 0.0027 / 0.9707 | 0.0167 / 0.9937 → 0.0167 / 0.9937 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0435` | en | 3 | X | 0.1998 / 0.9707 → 0.1998 / 0.9707 | 0.5356 / 0.9980 → 0.5356 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0484` | en | 2 | X | 0.0414 / 0.9707 → 0.0414 / 0.9707 | 0.0165 / 0.9937 → 0.0165 / 0.9937 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0510` | en | 3 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.1304 / 0.9980 → 0.1304 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0514` | en | 1 | X | 0.1576 / 0.9707 → 0.1576 / 0.9707 | 0.9262 / 0.9995 → 0.9262 / 0.9995 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0526` | en | 4 | X | 0.0001 / 0.7739 → 0.0001 / 0.7739 | 0.0250 / 0.9980 → 0.0250 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0555` | en | 3 | X | 0.0105 / 0.9707 → 0.0105 / 0.9707 | 0.0055 / 0.9980 → 0.0055 / 0.9980 |
| + | p4_catlang_B | `p4clb_rl_v6naten_nguyen_ban_0561` | en | 4 | X | 0.0001 / 0.7739 → 0.0001 / 0.7739 | 0.1028 / 0.9980 → 0.1028 / 0.9980 |
| + | p4_dieukien_kenh:app_goi_ghi_lai | `p4dk_app_goi_ghi_lai_v6naten_nguyen_ban_0146` | en | 2 | GX | 0.0338 / 0.9707 → 0.0338 / 0.9707 | 0.0000 / 0.9937 → 0.0000 / 0.9937 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0214` | en | 2 | X | 0.0017 / 0.9707 → 0.0017 / 0.9707 | 0.0762 / 0.9937 → 0.0762 / 0.9937 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0347` | en | 1 | G | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0410` | en | 4 | GX | 0.0356 / 0.7739 → 0.0356 / 0.7739 | 0.0052 / 0.9980 → 0.0052 / 0.9980 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0429` | en | 0 | G | 0.0070 / 0.8965 → 0.0070 / 0.8965 | 0.0170 / 0.9995 → 0.0170 / 0.9995 |
| + | p4_dieukien_kenh:app_zalo_tin_nhan | `p4dk_app_zalo_tin_nhan_v6naten_nguyen_ban_0447` | en | 0 | GX | 0.0010 / 0.8965 → 0.0010 / 0.8965 | 0.0068 / 0.9995 → 0.0068 / 0.9995 |
| + | p4_dieukien_kenh:goc | `v6nat_nguyen_ban_0282` | vi | 0 | X | 0.0001 / 0.9980 → 0.0001 / 0.9980 | 0.0000 / 0.9570 → 0.0000 / 0.9570 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0034` | en | 3 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0047` | en | 4 | G | 0.0417 / 0.7739 → 0.0417 / 0.7739 | 0.0097 / 0.9980 → 0.0097 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0117` | en | 3 | X | 0.0046 / 0.9707 → 0.0046 / 0.9707 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0214` | en | 2 | GX | 0.0857 / 0.9707 → 0.0857 / 0.9707 | 0.5192 / 0.9937 → 0.5192 / 0.9937 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0303` | en | 3 | G | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0364` | en | 1 | G | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0000 / 0.9995 → 0.0000 / 0.9995 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0382` | en | 4 | GX | 0.0204 / 0.7739 → 0.0204 / 0.7739 | 0.0105 / 0.9980 → 0.0105 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0392` | en | 3 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_aac32_only_v6naten_nguyen_ban_0410` | en | 4 | G | 0.0001 / 0.7739 → 0.0001 / 0.7739 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_ns1_only_v6nat_nguyen_ban_0303` | vi | 4 | X | 0.0202 / 0.9912 → 0.0202 / 0.9912 | 0.0140 / 0.9814 → 0.0140 / 0.9814 |
| + | p4_tachkenh | `p4tk_ns1_only_v6nat_nguyen_ban_0578` | vi | 1 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_tachkenh | `p4tk_ns1_only_v6naten_nguyen_ban_0382` | en | 4 | GX | 0.0010 / 0.7739 → 0.0010 / 0.7739 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |
| + | p4_tachkenh | `p4tk_ns2_agc_only_v6naten_nguyen_ban_0487` | en | 2 | X | 0.0001 / 0.9707 → 0.0001 / 0.9707 | 0.0080 / 0.9937 → 0.0080 / 0.9937 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l00` | vi | 4 | X | 0.0941 / 0.9912 → 0.0941 / 0.9912 | 0.3140 / 0.9814 → 0.3140 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l01` | vi | 4 | X | 0.8710 / 0.9912 → 0.8710 / 0.9912 | 0.4846 / 0.9814 → 0.4846 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l02` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0782 / 0.9814 → 0.0782 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l03` | vi | 4 | X | 0.0648 / 0.9912 → 0.0648 / 0.9912 | 0.0228 / 0.9814 → 0.0228 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l04` | vi | 4 | X | 0.0994 / 0.9912 → 0.0994 / 0.9912 | 0.0618 / 0.9814 → 0.0618 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_cRZDhv6WT-M_l05` | vi | 4 | X | 0.0323 / 0.9912 → 0.0323 / 0.9912 | 0.9173 / 0.9814 → 0.9173 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l02` | vi | 1 | GX | 0.0787 / 0.9912 → 0.0787 / 0.9912 | 0.0361 / 0.9814 → 0.0361 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l03` | vi | 1 | GX | 0.8895 / 0.9912 → 0.8895 / 0.9912 | 0.8348 / 0.9814 → 0.8348 / 0.9814 |
| + | p4_tepdai_dev_vi | `p4td_that_yt_pm5USLI87_0_l04` | vi | 1 | X | 0.0637 / 0.9912 → 0.0637 / 0.9912 | 0.0791 / 0.9814 → 0.0791 / 0.9814 |
| + | p4_that_ngoai_cvvi | `p4tn_cvvi_common_voice_vi_23380405` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_cvvi | `p4tn_cvvi_common_voice_vi_23392020` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_cvvi | `p4tn_cvvi_common_voice_vi_23392038` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_cvvi | `p4tn_cvvi_common_voice_vi_23763793` | vi | 1 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_027d5f2a99df` | vi | 1 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_1b987e56c931` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_1d72a09b2eff` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0206 / 0.9814 → 0.0206 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_7654bae94ff9` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_7f56de3e4642` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_86d325dd8e68` | vi | 1 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_c775f3c81be5` | vi | 2 | X | 0.0001 / 0.9980 → 0.0001 / 0.9980 | 0.0000 / 0.9937 → 0.0000 / 0.9937 |
| + | p4_that_ngoai_fosd2 | `p4tn2_fosd_fd16616258e9` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_1b987e56c931` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_86d325dd8e68` | vi | 1 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_bb9aabb56e5a` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0154 / 0.9814 → 0.0154 / 0.9814 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_c775f3c81be5` | vi | 2 | X | 0.0001 / 0.9980 → 0.0001 / 0.9980 | 0.0000 / 0.9937 → 0.0000 / 0.9937 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_d641698966e5` | vi | 1 | X | 0.0331 / 0.9912 → 0.0331 / 0.9912 | 0.1145 / 0.9814 → 0.1145 / 0.9814 |
| + | p4_that_ngoai_fosd | `p4tn_fosd_fosd_fd16616258e9` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_vlsp2 | `p4tn2_vlsp_19bc7dc2e731` | vi | 2 | X | 0.0001 / 0.9980 → 0.0001 / 0.9980 | 0.0088 / 0.9937 → 0.0088 / 0.9937 |
| + | p4_that_ngoai_vlsp2 | `p4tn2_vlsp_6afbf35794a1` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_vlsp2 | `p4tn2_vlsp_7711e779872a` | vi | 1 | X | 0.0208 / 0.9912 → 0.0208 / 0.9912 | 0.1335 / 0.9814 → 0.1335 / 0.9814 |
| + | p4_that_ngoai_vlsp | `p4tn_vlsp_vlsp_19bc7dc2e731` | vi | 2 | X | 0.0001 / 0.9980 → 0.0001 / 0.9980 | 0.0088 / 0.9937 → 0.0088 / 0.9937 |
| + | p4_that_ngoai_vlsp | `p4tn_vlsp_vlsp_530fc0eaf55f` | vi | 4 | X | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.1236 / 0.9814 → 0.1236 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_Y_ANoRNe9uI_020500` | vi | 3 | X | 0.0001 / 0.9932 → 0.0001 / 0.9932 | 0.0272 / 0.9814 → 0.0272 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrEpCRQvzZY_162100` | vi | 2 | X | 0.0113 / 0.9980 → 0.0113 / 0.9980 | 0.2324 / 0.9937 → 0.2324 / 0.9937 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrcJONmF1bM_015700` | vi | 4 | G | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0000 / 0.9814 → 0.0000 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrcJONmF1bM_024100` | vi | 4 | GX | 0.0471 / 0.9912 → 0.0471 / 0.9912 | 0.0364 / 0.9814 → 0.0364 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrcJONmF1bM_039700` | vi | 4 | GX | 0.0114 / 0.9912 → 0.0114 / 0.9912 | 0.1627 / 0.9814 → 0.1627 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrcJONmF1bM_049300` | vi | 4 | GX | 0.0001 / 0.9912 → 0.0001 / 0.9912 | 0.0388 / 0.9814 → 0.0388 / 0.9814 |
| + | p4_that_ngoai_yodas2 | `p4tn_yodas2_YrcJONmF1bM_050500` | vi | 4 | G | 0.0897 / 0.9912 → 0.0897 / 0.9912 | 0.9615 / 0.9814 → 0.9615 / 0.9814 |
| + | p4_vangtruoc | `p4vt_that_v6naten_nguyen_ban_0148` | en | 4 | G | 0.0001 / 0.7739 → 0.0001 / 0.7739 | 0.0000 / 0.9980 → 0.0000 / 0.9980 |

### Mục 6b (định nghĩa #480, chỉ để thông tin)

- vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % so nền cùng manifest: vi 62/1590 → 104/1590 (+2.64); en 23/1078 → 55/1078 (+2.97)
- không bộ nào thêm ≥ 3 tệp thật bị báo: p4_tepdai_dev_vi vi: +9; p4_that_ngoai_vlsp2 vi: +3; p4_that_ngoai_fosd vi: +6; p4_that_ngoai_fosd2 vi: +8; p4_that_ngoai_yodas2 vi: +7; p4_that_ngoai_cvvi vi: +4; p4_dieukien_kenh:app_zalo_tin_nhan en: +5; p4_catlang_B en: +14; p4_tachkenh en: +11
- ⇒ 6b (#480): **TRƯỢT**

