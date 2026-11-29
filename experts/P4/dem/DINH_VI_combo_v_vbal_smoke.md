# DINH VI P4 - combo_v_vbal vs fuse1 (tap goc co wav 9253 tep, SMOKE limit 2/(bo, kind); ngan sach f03 0.005, 23/10 16:50)

## (a) Req 10 (moc <= 500 ms, chi tieu >= 0,78) / Req 11 (IoU, chi tieu >= 0,80) tach kenh

| bo | chi so | n fuse1 | fuse1 | arm | Delta | CI95 arm | CI95 Delta |
|---|---|---|---|---|---|---|---|
| v6natvi | 10_ghep | 16 | 0.438 | 0.500 | 0.062 | [+0.196, +0.747] | [+0.000, +0.151] |
| v6natvi | 10_xoa | 10 | 0.000 | 0.100 | 0.100 | [+0.000, +0.217] | [+0.000, +0.217] |
| v6natvi | 11_ghep | 10 | 0.394 | 0.442 | 0.049 | [+0.286, +0.596] | [+0.000, +0.118] |
| v6naten | 10_ghep | 19 | 0.526 | 0.579 | 0.053 | [+0.326, +0.778] | [+0.000, +0.178] |
| v6naten | 10_xoa | 7 | 0.571 | 0.571 | 0.000 | [+0.200, +1.000] | [+0.000, +0.000] |
| v6naten | 11_ghep | 12 | 0.620 | 0.681 | 0.061 | [+0.442, +0.871] | [-0.047, +0.177] |

n = so thao tac that (Req 11: so thao tac ghep CO dong giao, nhu req_check). CI 95 % bootstrap theo nguoi noi (50 lan; '-' = khong boot), ghep cap cung mau cho fuse1 va arm.

## (b) T4.4 vi tri moc that x do dai doan sua: % bat dung (edit_detected) / % moc <= 500 ms

| bo | kenh | nhom | n | fuse1 bat | fuse1 moc | arm bat | arm moc |
|---|---|---|---|---|---|---|---|
| v6natvi | ghep | hai_cho | 2 | 100 % | 50 % | 100 % | 50 % |
| v6natvi | ghep | mep<=1.0 | 1 | 0 % | 0 % | 0 % | 0 % |
| v6natvi | ghep | giua40-50 | 3 | 0 % | 0 % | 33 % | 33 % |
| v6natvi | ghep | khac | 10 | 80 % | 60 % | 80 % | 60 % |
| v6natvi | ghep | ngan | 12 | 67 % | 58 % | 75 % | 67 % |
| v6natvi | ghep | dai | 4 | 50 % | 0 % | 50 % | 0 % |
| v6natvi | xoa | hai_cho | 2 | 0 % | 0 % | 0 % | 0 % |
| v6natvi | xoa | giua40-50 | 1 | 0 % | 0 % | 0 % | 0 % |
| v6natvi | xoa | khac | 7 | 0 % | 0 % | 14 % | 14 % |
| v6natvi | xoa | ngan | 6 | 0 % | 0 % | 0 % | 0 % |
| v6natvi | xoa | dai | 4 | 0 % | 0 % | 25 % | 25 % |
| v6naten | ghep | hai_cho | 4 | 50 % | 50 % | 50 % | 50 % |
| v6naten | ghep | mep<=1.0 | 1 | 0 % | 0 % | 0 % | 0 % |
| v6naten | ghep | giua40-50 | 1 | 100 % | 100 % | 100 % | 100 % |
| v6naten | ghep | khac | 13 | 69 % | 54 % | 69 % | 62 % |
| v6naten | ghep | ngan | 12 | 75 % | 67 % | 75 % | 67 % |
| v6naten | ghep | dai | 7 | 43 % | 29 % | 43 % | 43 % |
| v6naten | xoa | giua40-50 | 1 | 0 % | 0 % | 0 % | 0 % |
| v6naten | xoa | khac | 6 | 67 % | 67 % | 67 % | 67 % |
| v6naten | xoa | ngan | 5 | 80 % | 80 % | 80 % | 80 % |
| v6naten | xoa | dai | 2 | 0 % | 0 % | 0 % | 0 % |

Nhom vi tri: hai_cho = tep kind da_hai_cho (ca hai thao tac); mep = khoang cach moc toi dau / cuoi tep (xoa: moi noi); giua40-50 = trung diem trong 40%-50% do dai tep; khac = con lai. Do dai: ngan = <= 3 tieng (n_words), dai = hon. Moi thao tac dem o MOT nhom vi tri va MOT nhom do dai.

## (c) T4.9 doi chung: tep KHONG co thao tac 03 bi gan dong 03 (tep final 04 khong tinh)

| nhom | lang | n | fuse1 | arm |
|---|---|---|---|---|
| benign | vi | 2 | 0 (0.0 %) | 0 (0.0 %) |
| chi02 | en | 10 | 0 (0.0 %) | 0 (0.0 %) |
| chi02 | vi | 12 | 0 (0.0 %) | 0 (0.0 %) |

benign = bo v6benign (tep that qua xu ly vo hai, expected 01). chi02 = tep natvi / naten chi co thao tac 02_* (nen_*, giong_*, doi_giong_ai): dong 03 lam nhan tep thanh 03 (sai). Arm khong co diem cho tep benign (arm_verify chi cham natvi / naten goc) -> cot arm cua benign = fuse1 (merge_frames giu nen).
