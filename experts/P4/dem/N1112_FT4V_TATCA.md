# FT-4v thay FT-2 ở MỌI cột vs chỉ cột P4 (vft4v), @ ngân sách 0,5 % (12/11 08:28)
Nền so: ghep_thu_p4_vft4v_ns005 (chỉ ghep/xoa). Mới: + den/voi/spl/ttsr từ fuse1' FT-4v (cột P3 thô, CHƯA qua p3_v2 — p3_v2 xếp chồng trên fuse1 FT-2 nên phải học lại).

## p4_vft4v_ns005
# Ghep thu `p4_vft4v_ns005` - OOF natvi / naten goc, diem van hanh {'f03': 0.005, 'freg': 0.005, 'fh': 0.0025, 'ftts': 0.0, 'fspl': 0.0, 'snap': False, 'typed': False}

Tep thieu trong OOF lane (giu diem nen): {'ghep': 4397, 'xoa': 4397}

| bo | | Req 1 | Req 2 | Req 3 | Req 4 | Req 9 | 7a | 7b | 6 | 8a |
|---|---|---|---|---|---|---|---|---|---|---|
| v6naten | nen | 0.620 | 0.552 | 0.985 | 0.038 | 0.000 | 0.784 | 0.348 | 0.000 | nan |
| v6naten | MOI | 0.654 | 0.598 | 0.987 | 0.035 | 0.000 | 0.854 | 0.383 | 0.000 | nan |
| v6natvi | nen | 0.482 | 0.388 | 0.961 | 0.070 | 0.000 | 0.598 | 0.197 | 0.000 | 0.000 |
| v6natvi | MOI | 0.513 | 0.435 | 0.963 | 0.075 | 0.000 | 0.684 | 0.230 | 0.000 | 0.000 |

## Vu oan tep that theo kenh (ty le tep that co dong cua kenh) - kiem ngan sach

| bo | kenh | nen | MOI |
|---|---|---|---|
| v6naten | 02_giong_cuc_bo | 0.002 | 0.002 |
| v6naten | 02_giong_toan_cuc/toan | 0.005 | 0.005 |
| v6naten | 02_nen_cuc_bo | 0.011 | 0.011 |
| v6naten | 02_nen_toan_cuc/toan | 0.005 | 0.005 |
| v6naten | 03_ghep_giong_that | 0.018 | 0.015 |
| v6natvi | 02_giong_cuc_bo | 0.002 | 0.002 |
| v6natvi | 02_giong_toan_cuc/toan | 0.004 | 0.004 |
| v6natvi | 02_nen_cuc_bo | 0.021 | 0.021 |
| v6natvi | 02_nen_toan_cuc/toan | 0.003 | 0.003 |
| v6natvi | 03_ghep_giong_that | 0.040 | 0.044 |

## % dung theo kieu (o tut > 5 diem danh dau !)

| bo | kieu | n | nen | MOI | |
|---|---|---|---|---|---|
| v6naten | da_ghep_giong | 39 | 0.49 | 0.67 |  |
| v6naten | da_ghep_nen | 39 | 0.62 | 0.72 |  |
| v6naten | da_hai_cho | 36 | 0.92 | 0.89 |  |
| v6naten | ghep_chen | 288 | 0.77 | 0.88 |  |
| v6naten | ghep_chen_ky | 57 | 0.63 | 0.75 |  |
| v6naten | ghep_chen_vung | 39 | 0.90 | 0.97 |  |
| v6naten | ghep_thay | 385 | 0.74 | 0.84 |  |
| v6naten | ghep_thay_ky | 76 | 0.58 | 0.70 |  |
| v6naten | ghep_thay_vung | 57 | 0.88 | 0.93 |  |
| v6naten | giong_cuc_bo | 388 | 0.86 | 0.86 |  |
| v6naten | giong_cuc_bo_ky | 39 | 0.87 | 0.87 |  |
| v6naten | giong_toan_cuc | 379 | 0.58 | 0.58 |  |
| v6naten | nen_cuc_bo | 322 | 0.22 | 0.22 |  |
| v6naten | nen_cuc_bo_ky | 37 | 0.81 | 0.81 |  |
| v6naten | nen_toan_cuc | 376 | 0.23 | 0.23 |  |
| v6naten | nguyen_ban | 586 | 0.97 | 0.98 |  |
| v6naten | xoa_loi | 370 | 0.30 | 0.39 |  |
| v6naten | xoa_loi_ky | 71 | 0.17 | 0.23 |  |
| v6naten | xoa_loi_vung | 53 | 0.42 | 0.43 |  |
| v6natvi | da_ghep_giong | 99 | 0.32 | 0.38 |  |
| v6natvi | da_ghep_nen | 96 | 0.25 | 0.32 |  |
| v6natvi | da_hai_cho | 99 | 0.53 | 0.61 |  |
| v6natvi | doi_giong_ai | 255 | 0.81 | 0.81 |  |
| v6natvi | ghep_chen | 295 | 0.51 | 0.66 |  |
| v6natvi | ghep_chen_ky | 142 | 0.31 | 0.36 |  |
| v6natvi | ghep_chen_vung | 100 | 0.82 | 0.82 |  |
| v6natvi | ghep_thay | 390 | 0.51 | 0.65 |  |
| v6natvi | ghep_thay_ky | 192 | 0.25 | 0.38 |  |
| v6natvi | ghep_thay_vung | 149 | 0.56 | 0.70 |  |
| v6natvi | giong_cuc_bo | 396 | 0.36 | 0.36 |  |
| v6natvi | giong_cuc_bo_ky | 100 | 0.31 | 0.31 |  |
| v6natvi | giong_toan_cuc | 393 | 0.49 | 0.49 |  |
| v6natvi | may_ca_file | 7 | 0.00 | 0.00 |  |
| v6natvi | may_chen | 13 | 0.77 | 0.62 | ! |
| v6natvi | may_thay | 18 | 0.78 | 0.61 | ! |
| v6natvi | nen_cuc_bo | 310 | 0.09 | 0.09 |  |
| v6natvi | nen_cuc_bo_ky | 100 | 0.78 | 0.77 |  |
| v6natvi | nen_toan_cuc | 396 | 0.22 | 0.21 |  |
| v6natvi | nguyen_ban | 593 | 0.93 | 0.93 |  |
| v6natvi | nguyen_ban_vsasv | 193 | 0.99 | 1.00 |  |
| v6natvi | xoa_loi | 386 | 0.23 | 0.25 |  |
| v6natvi | xoa_loi_ky | 187 | 0.06 | 0.09 |  |
| v6natvi | xoa_loi_vung | 138 | 0.20 | 0.28 |  |

## p4_ft4v_tatca_ns005
# Ghep thu `p4_ft4v_tatca_ns005` - OOF natvi / naten goc, diem van hanh {'f03': 0.005, 'freg': 0.005, 'fh': 0.0025, 'ftts': 0.0, 'fspl': 0.0, 'snap': False, 'typed': False}

Tep thieu trong OOF lane (giu diem nen): {'ghep': 4397, 'xoa': 4397}

| bo | | Req 1 | Req 2 | Req 3 | Req 4 | Req 9 | 7a | 7b | 6 | 8a |
|---|---|---|---|---|---|---|---|---|---|---|
| v6naten | nen | 0.620 | 0.552 | 0.985 | 0.038 | 0.000 | 0.784 | 0.348 | 0.000 | nan |
| v6naten | MOI | 0.670 | 0.617 | 0.988 | 0.035 | 0.000 | 0.853 | 0.383 | 0.000 | nan |
| v6natvi | nen | 0.482 | 0.388 | 0.961 | 0.070 | 0.000 | 0.598 | 0.197 | 0.000 | 0.000 |
| v6natvi | MOI | 0.540 | 0.468 | 0.968 | 0.069 | 0.000 | 0.684 | 0.230 | 0.000 | 0.000 |

## Vu oan tep that theo kenh (ty le tep that co dong cua kenh) - kiem ngan sach

| bo | kenh | nen | MOI |
|---|---|---|---|
| v6naten | 02_giong_cuc_bo | 0.002 | 0.006 |
| v6naten | 02_giong_toan_cuc/toan | 0.005 | 0.005 |
| v6naten | 02_nen_cuc_bo | 0.011 | 0.006 |
| v6naten | 02_nen_toan_cuc/toan | 0.005 | 0.005 |
| v6naten | 03_ghep_giong_that | 0.018 | 0.015 |
| v6natvi | 02_giong_cuc_bo | 0.002 | 0.013 |
| v6natvi | 02_giong_toan_cuc/toan | 0.004 | 0.004 |
| v6natvi | 02_nen_cuc_bo | 0.021 | 0.004 |
| v6natvi | 02_nen_toan_cuc/toan | 0.003 | 0.003 |
| v6natvi | 03_ghep_giong_that | 0.040 | 0.044 |

## % dung theo kieu (o tut > 5 diem danh dau !)

| bo | kieu | n | nen | MOI | |
|---|---|---|---|---|---|
| v6naten | da_ghep_giong | 39 | 0.49 | 0.64 |  |
| v6naten | da_ghep_nen | 39 | 0.62 | 0.72 |  |
| v6naten | da_hai_cho | 36 | 0.92 | 0.89 |  |
| v6naten | ghep_chen | 288 | 0.77 | 0.88 |  |
| v6naten | ghep_chen_ky | 57 | 0.63 | 0.75 |  |
| v6naten | ghep_chen_vung | 39 | 0.90 | 0.97 |  |
| v6naten | ghep_thay | 385 | 0.74 | 0.84 |  |
| v6naten | ghep_thay_ky | 76 | 0.58 | 0.70 |  |
| v6naten | ghep_thay_vung | 57 | 0.88 | 0.93 |  |
| v6naten | giong_cuc_bo | 388 | 0.86 | 0.86 |  |
| v6naten | giong_cuc_bo_ky | 39 | 0.87 | 0.90 |  |
| v6naten | giong_toan_cuc | 379 | 0.58 | 0.58 |  |
| v6naten | nen_cuc_bo | 322 | 0.22 | 0.41 |  |
| v6naten | nen_cuc_bo_ky | 37 | 0.81 | 0.86 |  |
| v6naten | nen_toan_cuc | 376 | 0.23 | 0.23 |  |
| v6naten | nguyen_ban | 586 | 0.97 | 0.97 |  |
| v6naten | xoa_loi | 370 | 0.30 | 0.39 |  |
| v6naten | xoa_loi_ky | 71 | 0.17 | 0.23 |  |
| v6naten | xoa_loi_vung | 53 | 0.42 | 0.43 |  |
| v6natvi | da_ghep_giong | 99 | 0.32 | 0.38 |  |
| v6natvi | da_ghep_nen | 96 | 0.25 | 0.32 |  |
| v6natvi | da_hai_cho | 99 | 0.53 | 0.61 |  |
| v6natvi | doi_giong_ai | 255 | 0.81 | 0.81 |  |
| v6natvi | ghep_chen | 295 | 0.51 | 0.66 |  |
| v6natvi | ghep_chen_ky | 142 | 0.31 | 0.35 |  |
| v6natvi | ghep_chen_vung | 100 | 0.82 | 0.82 |  |
| v6natvi | ghep_thay | 390 | 0.51 | 0.65 |  |
| v6natvi | ghep_thay_ky | 192 | 0.25 | 0.38 |  |
| v6natvi | ghep_thay_vung | 149 | 0.56 | 0.70 |  |
| v6natvi | giong_cuc_bo | 396 | 0.36 | 0.57 |  |
| v6natvi | giong_cuc_bo_ky | 100 | 0.31 | 0.55 |  |
| v6natvi | giong_toan_cuc | 393 | 0.49 | 0.50 |  |
| v6natvi | may_ca_file | 7 | 0.00 | 0.00 |  |
| v6natvi | may_chen | 13 | 0.77 | 0.62 | ! |
| v6natvi | may_thay | 18 | 0.78 | 0.61 | ! |
| v6natvi | nen_cuc_bo | 310 | 0.09 | 0.09 |  |
| v6natvi | nen_cuc_bo_ky | 100 | 0.78 | 0.90 |  |
| v6natvi | nen_toan_cuc | 396 | 0.22 | 0.23 |  |
| v6natvi | nguyen_ban | 593 | 0.93 | 0.91 |  |
| v6natvi | nguyen_ban_vsasv | 193 | 0.99 | 1.00 |  |
| v6natvi | xoa_loi | 386 | 0.23 | 0.25 |  |
| v6natvi | xoa_loi_ky | 187 | 0.06 | 0.09 |  |
| v6natvi | xoa_loi_vung | 138 | 0.20 | 0.28 |  |

