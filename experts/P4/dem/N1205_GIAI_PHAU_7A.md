# N1205 giải phẫu 7a vi (F1 ghép): nền `w6b2m3re` vs lưới `w6b2m3mulcq` — thước cuối, A2X, @ 0,5 %, vi (b) không VSS

## vft4v

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.978, 0.9863)}

ghép: P 0.8456 → 0.8429 (tp 701 → 687, fp 128 → 128); R 0.7898 → 0.7751 (hr 699 → 686 / 885)
xoá: tp 175 → 234, fp 53 → 170, hr 175 → 234 / 502
mất mốc ghép: doi_loai 13, final_03->03 13, tep_cong 13; tệp được thêm mốc ghép 0; tệp fp ghép tăng 1 (trong đó tệp có cộng lưới 1) / giảm 1

## vft4vs1

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.981, 0.9878)}

ghép: P 0.8609 → 0.8586 (tp 681 → 674, fp 110 → 111); R 0.7650 → 0.7571 (hr 677 → 670 / 885)
xoá: tp 171 → 242, fp 55 → 170, hr 171 → 243 / 502
mất mốc ghép: doi_loai 5, final_03->03 7, mat_dong 2, tep_cong 7; tệp được thêm mốc ghép 0; tệp fp ghép tăng 1 (trong đó tệp có cộng lưới 1) / giảm 0

## vft4vs2

Ngưỡng vi đổi (khoá, fold): không

ghép: P 0.8629 → 0.8607 (tp 705 → 692, fp 112 → 112); R 0.7966 → 0.7819 (hr 705 → 692 / 885)
xoá: tp 176 → 249, fp 67 → 192, hr 176 → 249 / 502
mất mốc ghép: doi_loai 11, final_03->03 13, mat_dong 2, tep_cong 13; tệp được thêm mốc ghép 0; tệp fp ghép tăng 0 (trong đó tệp có cộng lưới 0) / giảm 0

## Tổng 3 nền

fp_ghep_A 350, fp_ghep_B 351, fp_ghep_tang_o_tep_cong 2, fp_ghep_tep_giam 1, fp_ghep_tep_tang 2, fp_xoa_A 175, fp_xoa_B 532, hr_ghep_A 2081, hr_ghep_B 2048, hr_xoa_A 522, hr_xoa_B 726, mat_doi_loai 29, mat_final_03->03 33, mat_mat_dong 4, mat_tep_cong 33, nr_ghep_A 2655, nr_ghep_B 2655, nr_xoa_A 1506, nr_xoa_B 1506, tp_ghep_A 2087, tp_ghep_B 2053, tp_xoa_A 522, tp_xoa_B 725

## Ví dụ mốc ghép mất

| nền | tệp | kiểu | final cũ → mới | dòng ghép cũ / mới | dòng xoá mới | mốc (s) | tệp có cộng lưới |
|---|---|---|---|---|---|---|---|
| vft4v | v6nat_ghep_thay_0071 | doi_loai | 03 → 03 | 1 / 0 | 2 | 11.71–12.66 | True |
| vft4v | v6nat_ghep_thay_0158 | doi_loai | 03 → 03 | 1 / 0 | 2 | 3.07–7.15 | True |
| vft4v | v6nat_ghep_thay_0202 | doi_loai | 03 → 03 | 1 / 0 | 1 | 4.71–5.14 | True |
| vft4v | v6nat_ghep_thay_0210 | doi_loai | 03 → 03 | 1 / 0 | 2 | 6.15–6.22 | True |
| vft4v | v6nat_ghep_thay_0263 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.88–4.43 | True |
| vft4v | v6nat_ghep_thay_0266 | doi_loai | 03 → 03 | 1 / 0 | 2 | 3.21–4.99 | True |
| vft4v | v6nat_ghep_chen_0245 | doi_loai | 03 → 03 | 1 / 0 | 2 | 5.16–5.43 | True |
| vft4v | v6nat_ghep_chen_0264 | doi_loai | 03 → 03 | 1 / 0 | 2 | 7.01–8.53 | True |
| vft4v | v6nat_ghep_thay_vung_0027 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.61–3.01 | True |
| vft4v | v6nat_ghep_thay_vung_0088 | doi_loai | 03 → 03 | 1 / 1 | 1 | 2.14–2.32 | True |
| vft4v | v6nat_ghep_thay_vung_0144 | doi_loai | 03 → 03 | 1 / 0 | 2 | 6.12–6.38 | True |
| vft4v | v6nat_da_ghep_giong_0047 | doi_loai | 03 → 03 | 1 / 0 | 2 | 5.47–6.1 | True |

---

# N1205 giải phẫu 7a vi (F1 ghép): nền `w6b2m3re` vs lưới `w6b2m3mulcql` — thước cuối, A2X, @ 0,5 %, vi (b) không VSS

## vft4v

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.978, 0.9863)}

ghép: P 0.8456 → 0.8339 (tp 701 → 693, fp 128 → 138); R 0.7898 → 0.7808 (hr 699 → 691 / 885)
xoá: tp 175 → 233, fp 53 → 157, hr 175 → 233 / 502
mất mốc ghép: doi_loai 11, final_03->03 12, lech 1, tep_cong 12; tệp được thêm mốc ghép 4; tệp fp ghép tăng 11 (trong đó tệp có cộng lưới 7) / giảm 1

## vft4vs1

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.981, 0.9878)}

ghép: P 0.8609 → 0.8502 (tp 681 → 681, fp 110 → 120); R 0.7650 → 0.7638 (hr 677 → 676 / 885)
xoá: tp 171 → 238, fp 55 → 158, hr 171 → 239 / 502
mất mốc ghép: doi_loai 4, final_03->03 7, lech 1, mat_dong 2, tep_cong 6, tep_khong_cong 1; tệp được thêm mốc ghép 6; tệp fp ghép tăng 10 (trong đó tệp có cộng lưới 5) / giảm 0

## vft4vs2

Ngưỡng vi đổi (khoá, fold): không

ghép: P 0.8629 → 0.8488 (tp 705 → 696, fp 112 → 124); R 0.7966 → 0.7864 (hr 705 → 696 / 885)
xoá: tp 176 → 242, fp 67 → 182, hr 176 → 242 / 502
mất mốc ghép: doi_loai 11, final_03->03 14, lech 1, mat_dong 2, tep_cong 13, tep_khong_cong 1; tệp được thêm mốc ghép 5; tệp fp ghép tăng 12 (trong đó tệp có cộng lưới 5) / giảm 0

## Tổng 3 nền

fp_ghep_A 350, fp_ghep_B 382, fp_ghep_tang_o_tep_cong 17, fp_ghep_tep_giam 1, fp_ghep_tep_tang 33, fp_xoa_A 175, fp_xoa_B 497, hr_ghep_A 2081, hr_ghep_B 2063, hr_xoa_A 522, hr_xoa_B 714, mat_doi_loai 26, mat_final_03->03 33, mat_lech 3, mat_mat_dong 4, mat_tep_cong 31, mat_tep_khong_cong 2, nr_ghep_A 2655, nr_ghep_B 2655, nr_xoa_A 1506, nr_xoa_B 1506, tep_duoc_ghep 15, tp_ghep_A 2087, tp_ghep_B 2070, tp_xoa_A 522, tp_xoa_B 713

## Ví dụ mốc ghép mất

| nền | tệp | kiểu | final cũ → mới | dòng ghép cũ / mới | dòng xoá mới | mốc (s) | tệp có cộng lưới |
|---|---|---|---|---|---|---|---|
| vft4v | v6nat_ghep_thay_0071 | doi_loai | 03 → 03 | 1 / 0 | 2 | 11.71–12.66 | True |
| vft4v | v6nat_ghep_thay_0202 | doi_loai | 03 → 03 | 1 / 0 | 1 | 4.71–5.14 | True |
| vft4v | v6nat_ghep_thay_0210 | doi_loai | 03 → 03 | 1 / 0 | 2 | 6.15–6.22 | True |
| vft4v | v6nat_ghep_thay_0263 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.88–4.43 | True |
| vft4v | v6nat_ghep_chen_0245 | doi_loai | 03 → 03 | 1 / 0 | 2 | 5.16–5.43 | True |
| vft4v | v6nat_ghep_chen_0264 | doi_loai | 03 → 03 | 1 / 0 | 2 | 7.01–8.53 | True |
| vft4v | v6nat_ghep_thay_vung_0027 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.61–3.01 | True |
| vft4v | v6nat_ghep_thay_vung_0088 | doi_loai | 03 → 03 | 1 / 1 | 1 | 2.14–2.32 | True |
| vft4v | v6nat_ghep_thay_vung_0144 | doi_loai | 03 → 03 | 1 / 0 | 2 | 6.12–6.38 | True |
| vft4v | v6nat_da_ghep_giong_0046 | lech | 03 → 03 | 1 / 1 | 1 | 6.88–6.99 | True |
| vft4v | v6nat_da_ghep_giong_0047 | doi_loai | 03 → 03 | 1 / 0 | 2 | 5.47–6.1 | True |
| vft4v | v6nat_da_hai_cho_0088 | doi_loai | 03 → 03 | 2 / 1 | 1 | 1.1–1.26 | True |
