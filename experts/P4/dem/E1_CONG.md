# E1 bước 0 — cổng «lưới khung AAC» (h05) · 08/11/2026 16:58

OOF natvi / naten cfg goc (9010 tệp, ngoài tập khoá). Mã `experts/P4/e1_luoi_aac.py`; số chính thức kiểu ngansach3 (ngưỡng p99,5 max-cả-tệp, tệp thật cùng ngôn ngữ, fold khác).

## 1. Có lưới — theo nguồn × kind (4 s giữa tệp, hai nửa 2 s)

| nguồn | kind | n | có lưới ≥ 1 nửa (z ≥ 4) | hai nửa cùng pha (z ≥ 4, lệch ≤ 2 mẫu) | giả thuyết hay gặp |
|---|---|---|---|---|---|
| ami | da_ghep_giong | 6 | 0 (0%) | 0 (0%) |  |
| ami | da_ghep_nen | 10 | 1 (10%) | 0 (0%) | aac48 1 |
| ami | da_hai_cho | 11 | 1 (9%) | 0 (0%) | aac48 1 |
| ami | ghep_chen | 47 | 1 (2%) | 0 (0%) | aac44 1 |
| ami | ghep_chen_ky | 15 | 3 (20%) | 1 (7%) | aac44 2, aac48 1 |
| ami | ghep_chen_vung | 6 | 0 (0%) | 0 (0%) |  |
| ami | ghep_thay | 52 | 3 (6%) | 0 (0%) | aac48 2, aac44 1 |
| ami | ghep_thay_ky | 16 | 7 (44%) | 2 (12%) | aac44 6, aac16 1 |
| ami | ghep_thay_vung | 12 | 0 (0%) | 0 (0%) |  |
| ami | giong_cuc_bo | 57 | 7 (12%) | 0 (0%) | aac16 4, aac44 2 |
| ami | giong_cuc_bo_ky | 4 | 0 (0%) | 0 (0%) |  |
| ami | giong_toan_cuc | 53 | 2 (4%) | 0 (0%) | aac44 2 |
| ami | nen_cuc_bo | 42 | 2 (5%) | 0 (0%) | aac44 2 |
| ami | nen_cuc_bo_ky | 7 | 0 (0%) | 0 (0%) |  |
| ami | nen_toan_cuc | 58 | 2 (3%) | 0 (0%) | aac48 1, aac44 1 |
| ami | nguyen_ban | 62 | 7 (11%) | 0 (0%) | aac44 4, aac48 2 |
| ami | xoa_loi | 52 | 9 (17%) | 0 (0%) | aac44 4, aac48 4 |
| ami | xoa_loi_ky | 17 | 6 (35%) | 2 (12%) | aac44 4, aac16 2 |
| ami | xoa_loi_vung | 11 | 0 (0%) | 0 (0%) |  |
| celeb | da_ghep_giong | 29 | 3 (10%) | 0 (0%) | aac44 2, aac16 1 |
| celeb | da_ghep_nen | 40 | 1 (2%) | 0 (0%) | aac44 1 |
| celeb | da_hai_cho | 36 | 1 (3%) | 0 (0%) | aac48 1 |
| celeb | ghep_chen | 103 | 14 (14%) | 0 (0%) | aac48 7, aac16 4 |
| celeb | ghep_chen_ky | 54 | 12 (22%) | 5 (9%) | aac44 11, aac48 1 |
| celeb | ghep_chen_vung | 31 | 1 (3%) | 0 (0%) | aac48 1 |
| celeb | ghep_thay | 160 | 20 (12%) | 1 (1%) | aac48 9, aac44 6 |
| celeb | ghep_thay_ky | 78 | 14 (18%) | 5 (6%) | aac44 11, aac48 3 |
| celeb | ghep_thay_vung | 45 | 5 (11%) | 0 (0%) | aac44 3, aac48 2 |
| celeb | giong_cuc_bo | 154 | 12 (8%) | 1 (1%) | aac44 7, aac48 3 |
| celeb | giong_cuc_bo_ky | 39 | 4 (10%) | 0 (0%) | aac44 2, aac16 1 |
| celeb | giong_toan_cuc | 155 | 12 (8%) | 0 (0%) | aac48 6, aac44 4 |
| celeb | nen_cuc_bo | 133 | 13 (10%) | 1 (1%) | aac44 8, aac16 4 |
| celeb | nen_cuc_bo_ky | 25 | 2 (8%) | 0 (0%) | aac44 2 |
| celeb | nen_toan_cuc | 153 | 14 (9%) | 2 (1%) | aac44 9, aac48 3 |
| celeb | nguyen_ban | 233 | 30 (13%) | 4 (2%) | aac44 19, aac48 7 |
| celeb | xoa_loi | 153 | 26 (17%) | 3 (2%) | aac44 15, aac16 6 |
| celeb | xoa_loi_ky | 73 | 27 (37%) | 15 (21%) | aac44 22, aac48 4 |
| celeb | xoa_loi_vung | 56 | 6 (11%) | 0 (0%) | aac44 3, aac16 2 |
| edacc | da_ghep_giong | 22 | 2 (9%) | 0 (0%) | aac16 1, aac44 1 |
| edacc | da_ghep_nen | 10 | 1 (10%) | 0 (0%) | aac16 1 |
| edacc | da_hai_cho | 16 | 0 (0%) | 0 (0%) |  |
| edacc | ghep_chen | 112 | 11 (10%) | 0 (0%) | aac16 5, aac44 5 |
| edacc | ghep_chen_ky | 17 | 4 (24%) | 3 (18%) | aac44 4 |
| edacc | ghep_chen_vung | 18 | 1 (6%) | 0 (0%) | aac44 1 |
| edacc | ghep_thay | 140 | 10 (7%) | 0 (0%) | aac44 6, aac16 2 |
| edacc | ghep_thay_ky | 33 | 9 (27%) | 4 (12%) | aac44 7, aac16 1 |
| edacc | ghep_thay_vung | 26 | 3 (12%) | 0 (0%) | aac44 2, aac48 1 |
| edacc | giong_cuc_bo | 133 | 13 (10%) | 0 (0%) | aac16 7, aac44 3 |
| edacc | giong_cuc_bo_ky | 13 | 1 (8%) | 0 (0%) | aac48 1 |
| edacc | giong_toan_cuc | 132 | 10 (8%) | 0 (0%) | aac48 4, aac16 3 |
| edacc | nen_cuc_bo | 102 | 3 (3%) | 0 (0%) | aac16 2, aac44 1 |
| edacc | nen_cuc_bo_ky | 10 | 1 (10%) | 0 (0%) | aac48 1 |
| edacc | nen_toan_cuc | 135 | 8 (6%) | 0 (0%) | aac48 4, aac44 3 |
| edacc | nguyen_ban | 161 | 12 (7%) | 0 (0%) | aac16 4, aac48 4 |
| edacc | xoa_loi | 133 | 5 (4%) | 0 (0%) | aac16 2, aac44 2 |
| edacc | xoa_loi_ky | 37 | 14 (38%) | 9 (24%) | aac44 12, aac48 1 |
| edacc | xoa_loi_vung | 27 | 1 (4%) | 0 (0%) | aac44 1 |
| vox | da_ghep_giong | 31 | 14 (45%) | 3 (10%) | aac44 10, aac16 3 |
| vox | da_ghep_nen | 37 | 7 (19%) | 0 (0%) | aac44 4, aac16 2 |
| vox | da_hai_cho | 28 | 13 (46%) | 2 (7%) | aac44 11, aac48 1 |
| vox | ghep_chen | 52 | 27 (52%) | 9 (17%) | aac44 22, aac48 4 |
| vox | ghep_chen_ky | 40 | 9 (22%) | 7 (18%) | aac44 9 |
| vox | ghep_chen_vung | 33 | 17 (52%) | 6 (18%) | aac44 14, aac48 3 |
| vox | ghep_thay | 61 | 33 (54%) | 7 (11%) | aac44 30, aac48 2 |
| vox | ghep_thay_ky | 50 | 14 (28%) | 7 (14%) | aac44 10, aac48 2 |
| vox | ghep_thay_vung | 40 | 14 (35%) | 0 (0%) | aac44 11, aac48 2 |
| vox | giong_cuc_bo | 62 | 21 (34%) | 12 (19%) | aac44 20, aac48 1 |
| vox | giong_cuc_bo_ky | 30 | 14 (47%) | 7 (23%) | aac44 13, aac16 1 |
| vox | giong_toan_cuc | 62 | 4 (6%) | 1 (2%) | aac44 2, aac16 1 |
| vox | may_ca_file | 7 | 0 (0%) | 0 (0%) |  |
| vox | may_chen | 13 | 4 (31%) | 3 (23%) | aac44 4 |
| vox | may_thay | 18 | 5 (28%) | 2 (11%) | aac44 4, aac48 1 |
| vox | nen_cuc_bo | 47 | 17 (36%) | 7 (15%) | aac44 16, aac48 1 |
| vox | nen_cuc_bo_ky | 35 | 14 (40%) | 3 (9%) | aac44 9, aac48 4 |
| vox | nen_toan_cuc | 63 | 13 (21%) | 2 (3%) | aac44 6, aac48 5 |
| vox | nguyen_ban | 71 | 33 (46%) | 21 (30%) | aac44 29, aac16 3 |
| vox | xoa_loi | 61 | 29 (48%) | 6 (10%) | aac44 25, aac48 3 |
| vox | xoa_loi_ky | 47 | 14 (30%) | 7 (15%) | aac44 9, aac16 4 |
| vox | xoa_loi_vung | 42 | 23 (55%) | 10 (24%) | aac44 21, aac48 1 |
| voxp | da_ghep_giong | 12 | 7 (58%) | 0 (0%) | aac44 4, aac48 2 |
| voxp | da_ghep_nen | 20 | 7 (35%) | 0 (0%) | aac44 6, aac16 1 |
| voxp | da_hai_cho | 13 | 6 (46%) | 1 (8%) | aac44 4, aac48 2 |
| voxp | ghep_chen | 141 | 109 (77%) | 29 (21%) | aac44 81, aac48 15 |
| voxp | ghep_chen_ky | 28 | 14 (50%) | 3 (11%) | aac44 12, aac48 2 |
| voxp | ghep_chen_vung | 16 | 9 (56%) | 1 (6%) | aac44 7, aac48 2 |
| voxp | ghep_thay | 208 | 136 (65%) | 23 (11%) | aac44 103, aac48 19 |
| voxp | ghep_thay_ky | 31 | 20 (65%) | 5 (16%) | aac44 15, aac48 3 |
| voxp | ghep_thay_vung | 22 | 16 (73%) | 2 (9%) | aac44 15, aac16 1 |
| voxp | giong_cuc_bo | 210 | 127 (60%) | 18 (9%) | aac44 100, aac48 19 |
| voxp | giong_cuc_bo_ky | 23 | 13 (57%) | 2 (9%) | aac44 7, aac16 5 |
| voxp | giong_toan_cuc | 215 | 26 (12%) | 0 (0%) | aac48 12, aac44 8 |
| voxp | nen_cuc_bo | 186 | 129 (69%) | 51 (27%) | aac44 106, aac48 15 |
| voxp | nen_cuc_bo_ky | 23 | 20 (87%) | 5 (22%) | aac44 18, aac16 1 |
| voxp | nen_toan_cuc | 207 | 86 (42%) | 25 (12%) | aac44 67, aac48 17 |
| voxp | nguyen_ban | 377 | 305 (81%) | 130 (34%) | aac44 235, aac48 48 |
| voxp | xoa_loi | 215 | 154 (72%) | 35 (16%) | aac44 112, aac48 26 |
| voxp | xoa_loi_ky | 26 | 15 (58%) | 7 (27%) | aac44 13, aac16 1 |
| voxp | xoa_loi_vung | 22 | 17 (77%) | 4 (18%) | aac44 14, aac16 3 |
| vsasv | doi_giong_ai | 300 | 18 (6%) | 0 (0%) | aac16 8, aac48 5 |
| vsasv | nguyen_ban_vsasv | 200 | 32 (16%) | 2 (1%) | aac44 14, aac48 12 |
| vss | da_ghep_giong | 40 | 14 (35%) | 5 (12%) | aac44 11, aac48 2 |
| vss | da_ghep_nen | 23 | 4 (17%) | 1 (4%) | aac44 3, aac48 1 |
| vss | da_hai_cho | 36 | 12 (33%) | 2 (6%) | aac44 10, aac16 2 |
| vss | ghep_chen | 145 | 43 (30%) | 13 (9%) | aac44 39, aac48 3 |
| vss | ghep_chen_ky | 56 | 15 (27%) | 8 (14%) | aac44 13, aac16 1 |
| vss | ghep_chen_vung | 36 | 12 (33%) | 4 (11%) | aac44 11, aac48 1 |
| vss | ghep_thay | 179 | 55 (31%) | 23 (13%) | aac44 47, aac16 6 |
| vss | ghep_thay_ky | 72 | 20 (28%) | 11 (15%) | aac44 18, aac48 2 |
| vss | ghep_thay_vung | 65 | 22 (34%) | 6 (9%) | aac44 18, aac48 4 |
| vss | giong_cuc_bo | 184 | 147 (80%) | 85 (46%) | aac44 144, aac48 2 |
| vss | giong_cuc_bo_ky | 31 | 25 (81%) | 17 (55%) | aac44 25 |
| vss | giong_toan_cuc | 183 | 14 (8%) | 0 (0%) | aac16 7, aac44 6 |
| vss | nen_cuc_bo | 132 | 113 (86%) | 66 (50%) | aac44 111, aac48 2 |
| vss | nen_cuc_bo_ky | 40 | 33 (82%) | 16 (40%) | aac44 33 |
| vss | nen_toan_cuc | 184 | 40 (22%) | 10 (5%) | aac44 30, aac16 6 |
| vss | nguyen_ban | 296 | 264 (89%) | 202 (68%) | aac44 262, aac16 1 |
| vss | xoa_loi | 186 | 59 (32%) | 21 (11%) | aac44 47, aac16 6 |
| vss | xoa_loi_ky | 80 | 24 (30%) | 19 (24%) | aac44 22, aac16 1 |
| vss | xoa_loi_vung | 52 | 14 (27%) | 2 (4%) | aac44 9, aac16 3 |

**Có lưới ≥ 1 nửa, theo thủ thuật của bộ sinh** (`meta.thu_thuat`, mọi nguồn): bien_o_khoang_lang 127/280 (45%) · cat_lem_tu 197/719 (27%) · cat_o_khoang_lang_dai 271/891 (30%) · chuyen_tiep_120ms 43/91 (47%) · chuyen_tiep_60ms 39/99 (39%) · chuyen_tiep_90ms 45/90 (50%) · diem_qua_0 271/891 (30%) · khong_lam_muot 197/719 (27%) · khop_am_luong_lan_can 160/565 (28%) · khop_am_sac 160/565 (28%) · khop_nen_am 28/93 (30%) · khu_on_ca_tep_sau_khi_sua 21/140 (15%) · lam_muot_20ms 88/293 (30%) · lam_muot_30ms 106/322 (33%) · lam_muot_50ms 77/276 (28%) · lech_am_luong 118/443 (27%) · muc_nhe 127/280 (45%) · room_tone_ca_tep 241/770 (31%) · tay_aac_128 34/190 (18%) · tay_aac_64 156/181 (86%) · tay_chuan_hoa 22/199 (11%) · tay_mp3_96 29/200 (14%)

## 2. Ngưỡng max-cả-tệp (p99,5, fold khác) và tệp thật vượt ngưỡng

| ngôn ngữ | ngưỡng s theo fold 0–4 | tệp thật có lưới | tệp thật vượt ngưỡng fold của nó |
|---|---|---|---|
| vi | 3.09, 4.68, 4.69, 4.69, 4.70 | 413 / 939 | 22 / 939 |
| en | 6.35, 6.19, 6.17, 6.19, 6.06 | 348 / 679 | 5 / 679 |
| riêng vss | | 301 / 358 | 21 / 358 |
| riêng voxp | | 328 / 415 | 5 / 415 |

## 3. Mốc xoá `xoa_loi` (vss + voxp): verify_v1 (giải mã + ngưỡng ngansach3 chính thức) vs lưới (ngưỡng mục 2)

| nguồn | mốc | verify_v1 bắt | lưới bắt | verify_v1 sót | **lưới bắt trong số verify_v1 sót** | CI 95 % |
|---|---|---|---|---|---|---|
| vss | 186 | 51 (27%) | 35 (19%) | 135 | **27 / 135 = 20%** | [14%, 28%] |
| voxp | 215 | 79 (37%) | 37 (17%) | 136 | **24 / 136 = 18%** | [12%, 25%] |
| tong | 401 | 130 (32%) | 72 (18%) | 271 | **51 / 271 = 19%** | [15%, 24%] |

## 4. RTF (1 luồng tính, máy dùng chung — chỉ để so với ngưỡng)

- tệp 3.0 s: RTF **0.665** (giả thuyết None) · tệp 300 s (nối 60 tệp voxp, lưới đổi pha giữa các tệp): RTF **0.008** (giả thuyết None)

**Ghi chú của Claude (08/11, đọc lại):** hai mẫu đo ở trên đều không tìm thấy lưới («giả thuyết None»), nên chỉ đo bước dò lưới, **không đo bước quét** → số RTF này sai. Thời gian thật đo trên tệp có lưới khi chạy thử 07/11: 4–7 s cho tệp 6–14 s, tức **RTF ≈ 0,5–0,7** (1 luồng) — vẫn hụt rất xa 0,02. Lần chạy đầu (08/11 02:11) hỏng đúng ở bước chọn mẫu RTF; phần quét lấy từ bộ đệm `experts/P4/cache/e1/tep.pkl`.
**Vu oan của chính bộ dò lưới:** VSS thật 21/358 = 5,9 % vượt ngưỡng fold của nó (ngưỡng fold 0 = 3,09 so với 4,7 ở fold 1–4: VSS dồn vào fold 0, ngưỡng fold 0 đặt từ fold không có VSS) — cùng bệnh «VSS một fold» của kênh xoá.

## 5. Kết luận cổng

- RTF ≤ 0,02 cả hai độ dài: **KHÔNG ĐẠT** (0.665 / 0.008)
- bắt ≥ 25 % mốc xoá verify_v1 bỏ sót (vss + voxp `xoa_loi`, n ≥ 100): **KHÔNG ĐẠT** (51 / 271 = 19%, n mốc 401)
- **KHÔNG QUA CỔNG → dừng E1 theo giao thức (không chạy bước 1)**

Thời gian chạy: 5 s.
