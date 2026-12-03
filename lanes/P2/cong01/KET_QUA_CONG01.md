# Cổng 01 bản 1 — THỬ NGHIỆM (GPU fp32, OOF)

Sinh bởi `lanes/P2/cong01/hoc_cong.py`. Cổng học «tệp có dấu vết sửa (02 / 03)» so với «tệp thật (01)».
Tập tự nhiên natvi / naten 8684 tệp (OOF theo người nói). Ghi âm ngoài đời 2603 tệp (OOF theo nhóm kênh); bỏ: {'giu_rieng': 758, 'k1_04': 20}.
Nhóm giữ riêng (tập đo chung) không vào học, không vào đánh giá. Mọi số ở đây là OOF / dev, chưa phải số nộp (số nộp theo int8 trên CPU).

Luật cắm (P0 câu 8): ngưỡng cổng = phân vị 90 % điểm cổng của tệp thật tự nhiên cùng ngôn ngữ ở fold khác; tệp dưới ngưỡng đang bị gán 02 / 03 → 01.
Cột «ngưỡng gộp»: phân vị 90 % lấy trên tệp thật tự nhiên **và** ngoài đời (fold khác).

Biến thể: A = điểm kênh, chỉ tập tự nhiên, hồi quy logistic (gần baseline tài liệu) · B = điểm kênh + vector XLS-R ba tầng, chỉ tự nhiên · C = điểm kênh, tự nhiên + ngoài đời · D = điểm kênh + vector XLS-R, tự nhiên + ngoài đời. B–D: mạng hai lớp, 3 hạt giống.

## 1. Khả năng tách và tỉ lệ tệp bị cổng báo

| Biến thể | AUC tự nhiên vi / en | AUC ngoài đời vi / en | Tệp thật tự nhiên bị báo vi / en | Tệp thật ngoài đời bị báo vi / en (ngưỡng tự nhiên) | (ngưỡng gộp) |
|---|---|---|---|---|---|
| A_kenh_tn_lr | 0.778 / 0.899 | 0.795 / 0.863 | 17.0 % / 10.0 % | 4.7 % / 26.8 % | 7.2 % / 23.6 % |
| B_kenhgop_tn_mlp | 0.830 / 0.930 | 0.795 / 0.858 | 19.3 % / 10.0 % | 12.1 % / 30.6 % | 11.5 % / 22.9 % |
| C_kenh_tnngoai_mlp | 0.848 / 0.936 | 0.861 / 0.909 | 18.6 % / 10.3 % | 3.9 % / 20.4 % | 5.1 % / 16.6 % |
| D_kenhgop_tnngoai_mlp | 0.842 / 0.937 | 0.850 / 0.896 | 18.7 % / 10.4 % | 3.1 % / 20.4 % | 5.5 % / 20.4 % |

## 2. Tập tự nhiên trước / sau khi cắm cổng (OOF; Req 2 = bắt sửa, Req 4 = vu oan)

| Biến thể | ngân sách | vi Req 2 | vi Req 4 | en Req 2 | en Req 4 |
|---|---|---|---|---|---|
| không cổng | ns3 | 0.448 | 4.9 % | 0.600 | 3.2 % |
| A_kenh_tn_lr | ns3 | 0.301 | 3.4 % | 0.519 | 2.2 % |
| B_kenhgop_tn_mlp | ns3 | 0.341 | 3.5 % | 0.543 | 2.1 % |
| C_kenh_tnngoai_mlp | ns3 | 0.399 | 4.2 % | 0.593 | 2.7 % |
| D_kenhgop_tnngoai_mlp | ns3 | 0.360 | 3.6 % | 0.560 | 1.4 % |
| không cổng | F | 0.561 | 9.6 % | 0.712 | 7.1 % |
| A_kenh_tn_lr | F | 0.384 | 6.3 % | 0.602 | 4.5 % |
| B_kenhgop_tn_mlp | F | 0.412 | 5.7 % | 0.632 | 3.9 % |
| C_kenh_tnngoai_mlp | F | 0.486 | 7.3 % | 0.692 | 4.0 % |
| D_kenhgop_tnngoai_mlp | F | 0.434 | 5.7 % | 0.655 | 3.5 % |

## 3. Ghi âm ngoài đời trước / sau khi cắm cổng (giải mã lại điểm e2e GPU, nhóm không giữ riêng)

Hai cách đặt ngưỡng kênh: `tn_hc` ≈ sản phẩm hiện tại; `max_diem` = cách «max» đề nghị P0 (`KET_QUA_NGUONG_GOP.md`). Ngưỡng cổng: tự nhiên.

| Bộ | ngân sách / ngưỡng kênh | Cổng | Req 2 bắt sửa | Req 4 vu oan |
|---|---|---|---|---|
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `tn_hc` | không cổng | 423/960 = 44.1 % | **25/305 = 8.2 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `tn_hc` | không cổng | 323/722 = 44.7 % | **9/207 = 4.3 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `tn_hc` | không cổng | 174/252 = 69.0 % | **15/157 = 9.6 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `tn_hc` | A_kenh_tn_lr | 208/960 = 21.7 % | **4/305 = 1.3 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `tn_hc` | A_kenh_tn_lr | 172/722 = 23.8 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `tn_hc` | A_kenh_tn_lr | 158/252 = 62.7 % | **10/157 = 6.4 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `tn_hc` | B_kenhgop_tn_mlp | 287/960 = 29.9 % | **9/305 = 3.0 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `tn_hc` | B_kenhgop_tn_mlp | 189/722 = 26.2 % | **2/207 = 1.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `tn_hc` | B_kenhgop_tn_mlp | 159/252 = 63.1 % | **12/157 = 7.6 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `tn_hc` | C_kenh_tnngoai_mlp | 312/960 = 32.5 % | **7/305 = 2.3 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `tn_hc` | C_kenh_tnngoai_mlp | 242/722 = 33.5 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `tn_hc` | C_kenh_tnngoai_mlp | 173/252 = 68.7 % | **14/157 = 8.9 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `tn_hc` | D_kenhgop_tnngoai_mlp | 239/960 = 24.9 % | **2/305 = 0.7 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `tn_hc` | D_kenhgop_tnngoai_mlp | 186/722 = 25.8 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `tn_hc` | D_kenhgop_tnngoai_mlp | 158/252 = 62.7 % | **13/157 = 8.3 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `max_diem` | không cổng | 321/960 = 33.4 % | **7/305 = 2.3 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `max_diem` | không cổng | 275/722 = 38.1 % | **4/207 = 1.9 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `max_diem` | không cổng | 154/252 = 61.1 % | **9/157 = 5.7 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `max_diem` | A_kenh_tn_lr | 184/960 = 19.2 % | **4/305 = 1.3 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `max_diem` | A_kenh_tn_lr | 159/722 = 22.0 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `max_diem` | A_kenh_tn_lr | 138/252 = 54.8 % | **5/157 = 3.2 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `max_diem` | B_kenhgop_tn_mlp | 223/960 = 23.2 % | **5/305 = 1.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `max_diem` | B_kenhgop_tn_mlp | 159/722 = 22.0 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `max_diem` | B_kenhgop_tn_mlp | 143/252 = 56.7 % | **8/157 = 5.1 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `max_diem` | C_kenh_tnngoai_mlp | 272/960 = 28.3 % | **5/305 = 1.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `max_diem` | C_kenh_tnngoai_mlp | 230/722 = 31.9 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `max_diem` | C_kenh_tnngoai_mlp | 154/252 = 61.1 % | **9/157 = 5.7 %** |
| vi cũ (`scrapevi`, 8 nhóm) | ns3 / `max_diem` | D_kenhgop_tnngoai_mlp | 198/960 = 20.6 % | **2/305 = 0.7 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | ns3 / `max_diem` | D_kenhgop_tnngoai_mlp | 161/722 = 22.3 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | ns3 / `max_diem` | D_kenhgop_tnngoai_mlp | 141/252 = 56.0 % | **9/157 = 5.7 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `tn_hc` | không cổng | 509/960 = 53.0 % | **39/305 = 12.8 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `tn_hc` | không cổng | 382/722 = 52.9 % | **10/207 = 4.8 %** |
| en (`scrapeen`, 23 nhóm) | F / `tn_hc` | không cổng | 190/252 = 75.4 % | **24/157 = 15.3 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `tn_hc` | A_kenh_tn_lr | 249/960 = 25.9 % | **8/305 = 2.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `tn_hc` | A_kenh_tn_lr | 205/722 = 28.4 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | F / `tn_hc` | A_kenh_tn_lr | 174/252 = 69.0 % | **18/157 = 11.5 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `tn_hc` | B_kenhgop_tn_mlp | 322/960 = 33.5 % | **14/305 = 4.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `tn_hc` | B_kenhgop_tn_mlp | 209/722 = 28.9 % | **2/207 = 1.0 %** |
| en (`scrapeen`, 23 nhóm) | F / `tn_hc` | B_kenhgop_tn_mlp | 171/252 = 67.9 % | **19/157 = 12.1 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `tn_hc` | C_kenh_tnngoai_mlp | 366/960 = 38.1 % | **11/305 = 3.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `tn_hc` | C_kenh_tnngoai_mlp | 282/722 = 39.1 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | F / `tn_hc` | C_kenh_tnngoai_mlp | 187/252 = 74.2 % | **20/157 = 12.7 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `tn_hc` | D_kenhgop_tnngoai_mlp | 268/960 = 27.9 % | **3/305 = 1.0 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `tn_hc` | D_kenhgop_tnngoai_mlp | 203/722 = 28.1 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | F / `tn_hc` | D_kenhgop_tnngoai_mlp | 170/252 = 67.5 % | **18/157 = 11.5 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `max_diem` | không cổng | 450/960 = 46.9 % | **22/305 = 7.2 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `max_diem` | không cổng | 352/722 = 48.8 % | **5/207 = 2.4 %** |
| en (`scrapeen`, 23 nhóm) | F / `max_diem` | không cổng | 170/252 = 67.5 % | **16/157 = 10.2 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `max_diem` | A_kenh_tn_lr | 241/960 = 25.1 % | **8/305 = 2.6 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `max_diem` | A_kenh_tn_lr | 200/722 = 27.7 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | F / `max_diem` | A_kenh_tn_lr | 153/252 = 60.7 % | **12/157 = 7.6 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `max_diem` | B_kenhgop_tn_mlp | 288/960 = 30.0 % | **10/305 = 3.3 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `max_diem` | B_kenhgop_tn_mlp | 194/722 = 26.9 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | F / `max_diem` | B_kenhgop_tn_mlp | 155/252 = 61.5 % | **12/157 = 7.6 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `max_diem` | C_kenh_tnngoai_mlp | 357/960 = 37.2 % | **9/305 = 3.0 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `max_diem` | C_kenh_tnngoai_mlp | 279/722 = 38.6 % | **1/207 = 0.5 %** |
| en (`scrapeen`, 23 nhóm) | F / `max_diem` | C_kenh_tnngoai_mlp | 167/252 = 66.3 % | **15/157 = 9.6 %** |
| vi cũ (`scrapevi`, 8 nhóm) | F / `max_diem` | D_kenhgop_tnngoai_mlp | 246/960 = 25.6 % | **3/305 = 1.0 %** |
| vi mới (`p2x_caovi` + bản sửa, 27 nhóm) | F / `max_diem` | D_kenhgop_tnngoai_mlp | 190/722 = 26.3 % | **0/207 = 0.0 %** |
| en (`scrapeen`, 23 nhóm) | F / `max_diem` | D_kenhgop_tnngoai_mlp | 152/252 = 60.3 % | **13/157 = 8.3 %** |
