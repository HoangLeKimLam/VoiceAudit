# DINH VI P4 - fcombo_v_vbal vs fuse1 (tap goc co wav 9550 tep; ngan sach f03 0.005, 23/10 19:07)

## (a) Req 10 (moc <= 500 ms, chi tieu >= 0,78) / Req 11 (IoU, chi tieu >= 0,80) tach kenh

| bo | chi so | n fuse1 | fuse1 | arm | Delta | CI95 arm | CI95 Delta |
|---|---|---|---|---|---|---|---|
| v6natvi | 10_ghep | 1546 | 0.352 | 0.429 | 0.078 | [+0.350, +0.468] | [+0.058, +0.095] |
| v6natvi | 10_xoa | 904 | 0.117 | 0.170 | 0.053 | [+0.093, +0.209] | [+0.038, +0.083] |
| v6natvi | 11_ghep | 677 | 0.513 | 0.596 | 0.083 | [+0.562, +0.613] | [+0.055, +0.108] |
| v6naten | 10_ghep | 1046 | 0.531 | 0.629 | 0.098 | [+0.593, +0.669] | [+0.078, +0.120] |
| v6naten | 10_xoa | 594 | 0.214 | 0.247 | 0.034 | [+0.210, +0.285] | [+0.010, +0.056] |
| v6naten | 11_ghep | 690 | 0.595 | 0.652 | 0.057 | [+0.629, +0.677] | [+0.036, +0.079] |

n = so thao tac that (Req 11: so thao tac ghep CO dong giao, nhu req_check). CI 95 % bootstrap theo nguoi noi (1000 lan; '-' = khong boot), ghep cap cung mau cho fuse1 va arm.

## (b) T4.4 vi tri moc that x do dai doan sua: % bat dung (edit_detected) / % moc <= 500 ms

| bo | kenh | nhom | n | fuse1 bat | fuse1 moc | arm bat | arm moc |
|---|---|---|---|---|---|---|---|
| v6natvi | ghep | hai_cho | 117 | 44 % | 32 % | 49 % | 35 % |
| v6natvi | ghep | mep<=0.55 | 14 | 43 % | 36 % | 64 % | 50 % |
| v6natvi | ghep | mep<=1.0 | 182 | 41 % | 31 % | 45 % | 39 % |
| v6natvi | ghep | giua40-50 | 198 | 44 % | 35 % | 51 % | 44 % |
| v6natvi | ghep | khac | 1035 | 44 % | 36 % | 51 % | 44 % |
| v6natvi | ghep | ngan | 1119 | 47 % | 43 % | 55 % | 51 % |
| v6natvi | ghep | dai | 427 | 35 % | 15 % | 38 % | 21 % |
| v6natvi | xoa | hai_cho | 83 | 8 % | 8 % | 13 % | 13 % |
| v6natvi | xoa | mep<=0.55 | 15 | 0 % | 0 % | 0 % | 0 % |
| v6natvi | xoa | mep<=1.0 | 124 | 6 % | 6 % | 15 % | 15 % |
| v6natvi | xoa | giua40-50 | 91 | 12 % | 12 % | 13 % | 13 % |
| v6natvi | xoa | khac | 591 | 14 % | 14 % | 19 % | 19 % |
| v6natvi | xoa | ngan | 587 | 13 % | 13 % | 18 % | 18 % |
| v6natvi | xoa | dai | 317 | 9 % | 9 % | 16 % | 16 % |
| v6naten | ghep | hai_cho | 51 | 71 % | 57 % | 73 % | 51 % |
| v6naten | ghep | mep<=0.55 | 25 | 64 % | 44 % | 68 % | 52 % |
| v6naten | ghep | mep<=1.0 | 140 | 65 % | 49 % | 73 % | 59 % |
| v6naten | ghep | giua40-50 | 138 | 64 % | 50 % | 74 % | 62 % |
| v6naten | ghep | khac | 692 | 66 % | 55 % | 77 % | 65 % |
| v6naten | ghep | ngan | 784 | 70 % | 61 % | 78 % | 70 % |
| v6naten | ghep | dai | 262 | 54 % | 29 % | 68 % | 41 % |
| v6naten | xoa | hai_cho | 29 | 17 % | 17 % | 21 % | 21 % |
| v6naten | xoa | mep<=0.55 | 20 | 10 % | 10 % | 15 % | 15 % |
| v6naten | xoa | mep<=1.0 | 101 | 21 % | 21 % | 29 % | 29 % |
| v6naten | xoa | giua40-50 | 55 | 18 % | 18 % | 16 % | 16 % |
| v6naten | xoa | khac | 389 | 23 % | 23 % | 26 % | 26 % |
| v6naten | xoa | ngan | 399 | 24 % | 24 % | 25 % | 25 % |
| v6naten | xoa | dai | 195 | 17 % | 17 % | 24 % | 24 % |

Nhom vi tri: hai_cho = tep kind da_hai_cho (ca hai thao tac); mep = khoang cach moc toi dau / cuoi tep (xoa: moi noi); giua40-50 = trung diem trong 40%-50% do dai tep; khac = con lai. Do dai: ngan = <= 3 tieng (n_words), dai = hon. Moi thao tac dem o MOT nhom vi tri va MOT nhom do dai.

## (c) T4.9 doi chung: tep KHONG co thao tac 03 bi gan dong 03 (tep final 04 khong tinh)

| nhom | lang | n | fuse1 | arm |
|---|---|---|---|---|
| benign | en | 270 | 5 (1.9 %) | 11 (4.1 %) |
| benign | vi | 270 | 18 (6.7 %) | 34 (12.6 %) |
| chi02 | en | 1467 | 18 (1.2 %) | 22 (1.5 %) |
| chi02 | vi | 1812 | 36 (2.0 %) | 45 (2.5 %) |

benign = bo v6benign (tep that qua xu ly vo hai, expected 01). chi02 = tep natvi / naten chi co thao tac 02_* (nen_*, giong_*, doi_giong_ai): dong 03 lam nhan tep thanh 03 (sai). Arm khong co diem cho tep benign (arm_verify chi cham natvi / naten goc) -> cot arm cua benign = fuse1 (merge_frames giu nen).
