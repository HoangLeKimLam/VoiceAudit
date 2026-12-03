# Quét ngân sách có / không cổng 01 — THỬ NGHIỆM (GPU fp32, OOF / dev)

Sinh bởi `lanes/P2/cong01/quet.py`. Ngân sách đi theo đường hình học qua ngân sách 3 (t = 0) và điểm F (t = 1): ns(t) = ns3^(1−t) · F^t, từng kênh; t ∈ -1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 2.
Cổng: luật P0 câu 8 (phân vị 90 % tệp thật tự nhiên, fold khác). Ngoài đời: nhóm không giữ riêng.

## 1. Bắt sửa (Req 2) ở cùng mức vu oan (Req 4)

Mỗi ô: Req 2 lớn nhất đạt được khi Req 4 ≤ mức, trên đường quét (nội suy tuyến tính giữa hai điểm kề). «—»: không điểm nào đủ thấp.

| Quần thể | ngưỡng kênh | Cổng | Req 4 ≤ 2 % | Req 4 ≤ 3 % | Req 4 ≤ 5 % |
|---|---|---|---|---|---|
| tự nhiên en | OOF | không cổng | — | 58.5 % | 68.2 % |
| tự nhiên en | OOF | A_kenh_tn_lr | 50.4 % | 57.0 % | 62.8 % |
| tự nhiên en | OOF | C_kenh_tnngoai_mlp | — | 61.9 % | 75.2 % |
| tự nhiên en | OOF | D_kenhgop_tnngoai_mlp | 60.9 % | 64.0 % | 71.3 % |
| tự nhiên vi | OOF | không cổng | — | — | 45.2 % |
| tự nhiên vi | OOF | A_kenh_tn_lr | — | 26.9 % | 34.5 % |
| tự nhiên vi | OOF | C_kenh_tnngoai_mlp | — | — | 42.3 % |
| tự nhiên vi | OOF | D_kenhgop_tnngoai_mlp | — | — | 40.3 % |
| en (`scrapeen`, 23 nhóm) | max_diem | không cổng | — | — | — |
| en (`scrapeen`, 23 nhóm) | max_diem | A_kenh_tn_lr | — | — | 57.9 % |
| en (`scrapeen`, 23 nhóm) | max_diem | C_kenh_tnngoai_mlp | — | — | — |
| en (`scrapeen`, 23 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | — | — | — |
| en (`scrapeen`, 23 nhóm) | tn_hc | không cổng | — | — | — |
| en (`scrapeen`, 23 nhóm) | tn_hc | A_kenh_tn_lr | — | — | — |
| en (`scrapeen`, 23 nhóm) | tn_hc | C_kenh_tnngoai_mlp | — | — | — |
| en (`scrapeen`, 23 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | — | — | — |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | không cổng | 32.7 % | 38.8 % | 43.3 % |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | A_kenh_tn_lr | 22.8 % | 27.9 % | 30.6 % |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | C_kenh_tnngoai_mlp | 33.7 % | 37.4 % | 42.3 % |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | 29.7 % | 29.7 % | 29.7 % |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | không cổng | — | — | — |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | A_kenh_tn_lr | 24.0 % | 28.6 % | 31.4 % |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | C_kenh_tnngoai_mlp | 31.0 % | 36.1 % | 43.0 % |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | 30.7 % | 31.7 % | 31.7 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | không cổng | 42.4 % | 50.7 % | 55.1 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | A_kenh_tn_lr | 31.7 % | 31.7 % | 31.7 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | C_kenh_tnngoai_mlp | 42.5 % | 42.5 % | 42.5 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | 28.5 % | 28.5 % | 28.5 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | không cổng | — | — | 53.1 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | A_kenh_tn_lr | 32.1 % | 32.1 % | 32.1 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | C_kenh_tnngoai_mlp | 43.1 % | 43.1 % | 43.1 % |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | 29.6 % | 29.6 % | 29.6 % |

## 2. Toàn bộ điểm quét (Req 4 vu oan · Req 2 bắt sửa)

| Quần thể | ngưỡng kênh | Cổng | t=-1 | t=-0.5 | t=0 | t=0.25 | t=0.5 | t=0.75 | t=1 | t=1.5 | t=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tự nhiên en | OOF | không cổng | 2.4 · 52 | 2.4 · 55 | 3.2 · 60 | 3.5 · 63 | 4.2 · 66 | 5.3 · 69 | 7.1 · 71 | 10.0 · 76 | 16.4 · 83 |
| tự nhiên en | OOF | A_kenh_tn_lr | 1.6 · 46 | 1.6 · 48 | 2.2 · 52 | 2.4 · 54 | 2.7 · 56 | 3.5 · 58 | 4.5 · 60 | 5.1 · 64 | 7.1 · 67 |
| tự nhiên en | OOF | C_kenh_tnngoai_mlp | 2.1 · 52 | 2.1 · 54 | 2.7 · 59 | 3.0 · 62 | 3.2 · 65 | 3.5 · 67 | 4.0 · 69 | 4.2 · 73 | 5.8 · 77 |
| tự nhiên en | OOF | D_kenhgop_tnngoai_mlp | 1.0 · 50 | 1.0 · 52 | 1.4 · 56 | 1.6 · 59 | 2.1 · 61 | 2.9 · 64 | 3.5 · 65 | 3.9 · 69 | 6.3 · 74 |
| tự nhiên vi | OOF | không cổng | 4.1 · 38 | 4.5 · 41 | 4.9 · 45 | 6.2 · 49 | 7.4 · 51 | 8.4 · 54 | 9.6 · 56 | 13.8 · 62 | 21.4 · 70 |
| tự nhiên vi | OOF | A_kenh_tn_lr | 2.7 · 25 | 3.0 · 27 | 3.4 · 30 | 4.4 · 33 | 5.3 · 35 | 5.8 · 37 | 6.3 · 38 | 8.1 · 42 | 11.3 · 47 |
| tự nhiên vi | OOF | C_kenh_tnngoai_mlp | 3.5 · 34 | 3.9 · 36 | 4.2 · 40 | 5.2 · 43 | 6.1 · 45 | 6.7 · 47 | 7.3 · 49 | 9.3 · 52 | 12.3 · 57 |
| tự nhiên vi | OOF | D_kenhgop_tnngoai_mlp | 3.2 · 31 | 3.4 · 33 | 3.6 · 36 | 4.2 · 39 | 5.1 · 41 | 5.6 · 42 | 5.7 · 43 | 8.1 · 47 | 11.5 · 51 |
| en (`scrapeen`, 23 nhóm) | max_diem | không cổng | 5.7 · 56 | 5.7 · 58 | 5.7 · 61 | 6.4 · 62 | 6.4 · 64 | 8.9 · 65 | 10.2 · 67 | 14.0 · 76 | 29.9 · 82 |
| en (`scrapeen`, 23 nhóm) | max_diem | A_kenh_tn_lr | 3.2 · 50 | 3.2 · 52 | 3.2 · 55 | 3.8 · 56 | 3.8 · 58 | 6.4 · 58 | 7.6 · 61 | 10.8 · 69 | 18.5 · 75 |
| en (`scrapeen`, 23 nhóm) | max_diem | C_kenh_tnngoai_mlp | 5.7 · 56 | 5.7 · 58 | 5.7 · 61 | 5.7 · 62 | 5.7 · 63 | 8.3 · 64 | 9.6 · 66 | 12.7 · 75 | 15.9 · 78 |
| en (`scrapeen`, 23 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | 5.7 · 52 | 5.7 · 53 | 5.7 · 56 | 6.4 · 57 | 6.4 · 57 | 7.0 · 58 | 8.3 · 60 | 10.2 · 67 | 14.0 · 72 |
| en (`scrapeen`, 23 nhóm) | tn_hc | không cổng | 7.6 · 63 | 8.9 · 64 | 9.6 · 69 | 10.2 · 72 | 10.8 · 74 | 12.7 · 75 | 15.3 · 75 | 20.4 · 79 | 32.5 · 84 |
| en (`scrapeen`, 23 nhóm) | tn_hc | A_kenh_tn_lr | 5.1 · 57 | 6.4 · 58 | 6.4 · 63 | 7.0 · 66 | 7.6 · 67 | 9.6 · 68 | 11.5 · 69 | 14.6 · 72 | 20.4 · 76 |
| en (`scrapeen`, 23 nhóm) | tn_hc | C_kenh_tnngoai_mlp | 7.0 · 62 | 8.3 · 64 | 8.9 · 69 | 9.6 · 71 | 10.2 · 73 | 11.5 · 73 | 12.7 · 74 | 14.0 · 77 | 16.6 · 79 |
| en (`scrapeen`, 23 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | 6.4 · 58 | 7.6 · 59 | 8.3 · 63 | 8.3 · 65 | 8.3 · 66 | 9.6 · 67 | 11.5 · 67 | 12.7 · 70 | 15.9 · 73 |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | không cổng | 1.0 · 29 | 1.3 · 31 | 2.3 · 33 | 2.3 · 37 | 3.0 · 39 | 4.3 · 42 | 7.2 · 47 | 12.5 · 54 | 23.3 · 64 |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | A_kenh_tn_lr | 0.3 · 17 | 0.7 · 18 | 1.3 · 19 | 1.3 · 21 | 1.3 · 22 | 2.0 · 23 | 2.6 · 25 | 3.0 · 28 | 3.9 · 31 |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | C_kenh_tnngoai_mlp | 0.7 · 25 | 1.0 · 27 | 1.6 · 28 | 1.6 · 31 | 1.6 · 33 | 2.3 · 35 | 3.0 · 37 | 3.6 · 40 | 4.3 · 42 |
| vi cũ (`scrapevi`, 8 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | 0.7 · 19 | 0.7 · 19 | 0.7 · 21 | 0.7 · 22 | 0.7 · 23 | 1.0 · 24 | 1.0 · 26 | 1.0 · 27 | 2.0 · 30 |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | không cổng | 7.2 · 38 | 7.5 · 40 | 8.2 · 44 | 8.9 · 46 | 8.9 · 47 | 10.5 · 49 | 12.8 · 53 | 19.3 · 61 | 28.2 · 69 |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | A_kenh_tn_lr | 0.3 · 19 | 0.7 · 20 | 1.3 · 22 | 1.3 · 22 | 1.3 · 23 | 2.0 · 24 | 2.6 · 26 | 3.0 · 29 | 4.3 · 31 |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | C_kenh_tnngoai_mlp | 1.3 · 27 | 1.6 · 29 | 2.3 · 32 | 2.3 · 34 | 2.3 · 34 | 3.0 · 36 | 3.6 · 38 | 4.3 · 41 | 4.9 · 43 |
| vi cũ (`scrapevi`, 8 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | 0.7 · 23 | 0.7 · 23 | 0.7 · 25 | 0.7 · 25 | 0.7 · 26 | 1.0 · 27 | 1.0 · 28 | 1.6 · 29 | 2.3 · 32 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | không cổng | 1.9 · 32 | 1.9 · 35 | 1.9 · 38 | 1.9 · 40 | 1.9 · 42 | 2.4 · 44 | 2.4 · 49 | 3.9 · 53 | 8.2 · 60 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | A_kenh_tn_lr | 0.0 · 18 | 0.0 · 20 | 0.0 · 22 | 0.0 · 23 | 0.0 · 24 | 0.5 · 25 | 0.5 · 28 | 0.5 · 30 | 1.0 · 32 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | C_kenh_tnngoai_mlp | 0.0 · 27 | 0.0 · 30 | 0.0 · 32 | 0.0 · 34 | 0.0 · 35 | 0.5 · 36 | 0.5 · 39 | 0.5 · 41 | 0.5 · 43 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | max_diem | D_kenhgop_tnngoai_mlp | 0.0 · 19 | 0.0 · 20 | 0.0 · 22 | 0.0 · 23 | 0.0 · 24 | 0.0 · 25 | 0.0 · 26 | 0.5 · 27 | 0.5 · 29 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | không cổng | 4.3 · 39 | 4.3 · 42 | 4.3 · 45 | 4.3 · 46 | 4.8 · 48 | 4.8 · 50 | 4.8 · 53 | 8.2 · 57 | 11.1 · 63 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | A_kenh_tn_lr | 0.0 · 19 | 0.0 · 21 | 0.0 · 24 | 0.0 · 24 | 0.5 · 25 | 0.5 · 26 | 0.5 · 28 | 1.0 · 30 | 1.0 · 32 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | C_kenh_tnngoai_mlp | 0.0 · 28 | 0.0 · 30 | 0.0 · 34 | 0.0 · 34 | 0.5 · 36 | 0.5 · 37 | 0.5 · 39 | 0.5 · 41 | 0.5 · 43 |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | tn_hc | D_kenhgop_tnngoai_mlp | 0.0 · 23 | 0.0 · 24 | 0.0 · 26 | 0.0 · 26 | 0.0 · 27 | 0.0 · 27 | 0.0 · 28 | 0.5 · 29 | 0.5 · 30 |
