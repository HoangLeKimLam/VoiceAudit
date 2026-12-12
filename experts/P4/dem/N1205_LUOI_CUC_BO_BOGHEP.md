# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | W6B2M3_RE | 0.8184 | 0.4739 | 0.7224 | 0.3466 | 9 | 0.8629 | 0.6783 | 0.8285 | 0.6180 | 0.817 / 0.810 / 0.828 | 3/3 |
| cuoi | MULC1 | 0.8084 | 0.5246 | 0.7104 | 0.4960 | 9 | 0.8629 | 0.6783 | 0.8285 | 0.6180 | 0.806 / 0.801 / 0.818 | 3/3 |
| cuoi | MULCQ99 | 0.8106 | 0.5251 | 0.7122 | 0.4821 | 9 | 0.8629 | 0.6783 | 0.8285 | 0.6180 | 0.808 / 0.805 / 0.819 | 3/3 |
| cuoi | MULCQG | 0.8166 | 0.5362 | 0.7194 | 0.4622 | 9 | 0.8629 | 0.6783 | 0.8285 | 0.6180 | 0.816 / 0.808 / 0.826 | 3/3 |
| cuoi | MULCG | 0.8161 | 0.5376 | 0.7183 | 0.4728 | 9 | 0.8629 | 0.6783 | 0.8285 | 0.6180 | 0.815 / 0.806 / 0.827 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

## Đếm trên đúng tập định giá lưới (natvi gốc không VSS)

| bound | moi xoa vi bat / tong | tep that bao (moi dong) | tep that bao (dong xoa) |
|---|---|---|---|
| gt_p4_w6b2m3re_vft4v_ns005 | 164 / 502 | 15 | 3 |
| gt_p4_w6b2m3mulcq_vft4v_ns005 | 225 / 502 | 15 | 3 |
| gt_p4_w6b2m3mulcqg_vft4v_ns005 | 211 / 502 | 15 | 3 |
| gt_p4_w6b2m3mulcg_vft4v_ns005 | 219 / 502 | 15 | 3 |
| gt_p4_w6b2m3re_vft4vs1_ns005 | 167 / 502 | 13 | 3 |
| gt_p4_w6b2m3mulcq_vft4vs1_ns005 | 239 / 502 | 13 | 3 |
| gt_p4_w6b2m3mulcqg_vft4vs1_ns005 | 224 / 502 | 13 | 3 |
| gt_p4_w6b2m3mulcg_vft4vs1_ns005 | 230 / 502 | 13 | 3 |
| gt_p4_w6b2m3re_vft4vs2_ns005 | 164 / 502 | 15 | 4 |
| gt_p4_w6b2m3mulcq_vft4vs2_ns005 | 239 / 502 | 15 | 4 |
| gt_p4_w6b2m3mulcqg_vft4vs2_ns005 | 225 / 502 | 15 | 4 |
| gt_p4_w6b2m3mulcg_vft4vs2_ns005 | 229 / 502 | 16 | 5 |

---

# N1205 giải phẫu 7a vi (F1 ghép): nền `w6b2m3re` vs lưới `w6b2m3mulcqg` — thước cuối, A2X, @ 0,5 %, vi (b) không VSS

## vft4v

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.978, 0.9863)}

ghép: P 0.8456 → 0.8454 (tp 701 → 700, fp 128 → 128); R 0.7898 → 0.7887 (hr 699 → 698 / 885)
xoá: tp 175 → 223, fp 53 → 115, hr 175 → 223 / 502
mất mốc ghép: doi_loai 1, final_03->03 1, tep_cong 1; tệp được thêm mốc ghép 0; tệp fp ghép tăng 0 (trong đó tệp có cộng lưới 0) / giảm 0

## vft4vs1

Ngưỡng vi đổi (khoá, fold): {('b1', 0.005): (0.981, 0.9878)}

ghép: P 0.8609 → 0.8604 (tp 681 → 678, fp 110 → 110); R 0.7650 → 0.7616 (hr 677 → 674 / 885)
xoá: tp 171 → 231, fp 55 → 132, hr 171 → 232 / 502
mất mốc ghép: doi_loai 1, final_03->03 3, mat_dong 2, tep_cong 3; tệp được thêm mốc ghép 0; tệp fp ghép tăng 0 (trong đó tệp có cộng lưới 0) / giảm 0

## vft4vs2

Ngưỡng vi đổi (khoá, fold): không

ghép: P 0.8629 → 0.8622 (tp 705 → 701, fp 112 → 112); R 0.7966 → 0.7921 (hr 705 → 701 / 885)
xoá: tp 176 → 241, fp 67 → 146, hr 176 → 241 / 502
mất mốc ghép: doi_loai 3, final_03->03 4, mat_dong 1, tep_cong 4; tệp được thêm mốc ghép 0; tệp fp ghép tăng 0 (trong đó tệp có cộng lưới 0) / giảm 0

## Tổng 3 nền

fp_ghep_A 350, fp_ghep_B 350, fp_xoa_A 175, fp_xoa_B 393, hr_ghep_A 2081, hr_ghep_B 2073, hr_xoa_A 522, hr_xoa_B 696, mat_doi_loai 5, mat_final_03->03 8, mat_mat_dong 3, mat_tep_cong 8, nr_ghep_A 2655, nr_ghep_B 2655, nr_xoa_A 1506, nr_xoa_B 1506, tp_ghep_A 2087, tp_ghep_B 2079, tp_xoa_A 522, tp_xoa_B 695

## Ví dụ mốc ghép mất

| nền | tệp | kiểu | final cũ → mới | dòng ghép cũ / mới | dòng xoá mới | mốc (s) | tệp có cộng lưới |
|---|---|---|---|---|---|---|---|
| vft4v | v6nat_ghep_thay_vung_0027 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.61–3.01 | True |
| vft4vs1 | v6nat_ghep_thay_0160 | mat_dong | 03 → 03 | 1 / 0 | 2 | 9.98–10.91 | True |
| vft4vs1 | v6nat_ghep_chen_0081 | doi_loai | 03 → 03 | 1 / 0 | 2 | 2.01–2.23 | True |
| vft4vs1 | v6nat_da_ghep_giong_0046 | mat_dong | 03 → 03 | 1 / 0 | 2 | 6.88–6.99 | True |
| vft4vs2 | v6nat_ghep_thay_0263 | doi_loai | 03 → 03 | 1 / 0 | 2 | 1.88–4.43 | True |
| vft4vs2 | v6nat_ghep_chen_0245 | doi_loai | 03 → 03 | 1 / 0 | 2 | 5.16–5.43 | True |
| vft4vs2 | v6nat_ghep_thay_vung_0144 | doi_loai | 03 → 03 | 1 / 0 | 2 | 6.12–6.38 | True |
| vft4vs2 | v6nat_da_ghep_giong_0046 | mat_dong | 03 → 03 | 1 / 0 | 2 | 6.88–6.99 | True |
