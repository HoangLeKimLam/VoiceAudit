# Học lại bản sao đầu «đổi giọng cả tệp» với tệp thật cào làm mẫu âm — THĂM DÒ

Sinh bởi `lanes/P2/dau_ca_tep/hoc_lai_giong.py`. Tập tự nhiên 19385 tệp (natvi + naten của gói P2) · tệp cào 2794 (thật nguyên bản 817, trong đó thuộc bộ âm cứng v1 77). Vector gộp của tệp cào trích trên GPU fp32.
Mô hình fold k không thấy người nói / nhóm kênh của fold k. Bộ cào là tập kiểm thử của nhóm: không chọn tham số nào ở đây để công bố.

## 1. Riêng đầu «đổi giọng cả tệp» (ngưỡng theo luật hệ thống, fh = 0,005, đặt trên tệp thật tự nhiên)

| Biến thể | Ngôn ngữ | Vu oan tệp thật tự nhiên (OOF) | Bắt đổi giọng tự nhiên (OOF) | **Vu oan tệp thật cào (nhóm kênh chưa thấy)** | Số nhóm kênh bị vu oan | Bắt đổi giọng trên tệp cào |
|---|---|---|---|---|---|---|
| goc | vi | 5/939 = 0.5 % | 474/700 = 67.7 % | **40/285 = 14.0 %** | 5/8 | 83/135 = 61.5 % |
| goc | en | 4/679 = 0.6 % | 311/400 = 77.8 % | **29/532 = 5.5 %** | 11/35 | 110/131 = 84.0 % |
| am_cung_x5 | vi | 6/939 = 0.6 % | 480/700 = 68.6 % | **25/285 = 8.8 %** | 5/8 | 79/135 = 58.5 % |
| am_cung_x5 | en | 6/679 = 0.9 % | 311/400 = 77.8 % | **18/532 = 3.4 %** | 8/35 | 107/131 = 81.7 % |
| that | vi | 8/939 = 0.9 % | 487/700 = 69.6 % | **30/285 = 10.5 %** | 6/8 | 81/135 = 60.0 % |
| that | en | 4/679 = 0.6 % | 321/400 = 80.2 % | **21/532 = 3.9 %** | 8/35 | 105/131 = 80.2 % |
| that_x5 | vi | 7/939 = 0.7 % | 496/700 = 70.9 % | **7/285 = 2.5 %** | 4/8 | 69/135 = 51.1 % |
| that_x5 | en | 5/679 = 0.7 % | 312/400 = 78.0 % | **16/532 = 3.0 %** | 8/35 | 103/131 = 78.6 % |
| cap | vi | 6/939 = 0.6 % | 472/700 = 67.4 % | **28/285 = 9.8 %** | 5/8 | 82/135 = 60.7 % |
| cap | en | 7/679 = 1.0 % | 313/400 = 78.2 % | **20/532 = 3.8 %** | 7/35 | 108/131 = 82.4 % |
| cap_x5 | vi | 10/939 = 1.1 % | 482/700 = 68.9 % | **17/285 = 6.0 %** | 4/8 | 70/135 = 51.9 % |
| cap_x5 | en | 4/679 = 0.6 % | 307/400 = 76.8 % | **15/532 = 2.8 %** | 6/35 | 106/131 = 80.9 % |

## 2. Tách điểm không phụ thuộc ngưỡng (AUC) và đánh đổi ở cùng mức phát hiện

«Vu oan cào ở cùng mức bắt»: đặt ngưỡng từng ngôn ngữ sao cho bắt được đúng tỉ lệ đổi giọng tự nhiên mà biến thể `goc` bắt ở ngưỡng hệ thống, rồi đếm vu oan trên tệp thật cào.

| Biến thể | Ngôn ngữ | AUC đổi giọng tự nhiên / thật tự nhiên | AUC đổi giọng tự nhiên / **thật cào** | AUC đổi giọng cào / thật cào | Vu oan cào ở cùng mức bắt |
|---|---|---|---|---|---|
| goc | vi | 0.942 | 0.868 | 0.868 | bắt 68 % → 34/285 = 11.9 % |
| goc | en | 0.987 | 0.957 | 0.974 | bắt 78 % → 27/532 = 5.1 % |
| am_cung_x5 | vi | 0.953 | 0.885 | 0.866 | bắt 68 % → 24/285 = 8.4 % |
| am_cung_x5 | en | 0.985 | 0.965 | 0.974 | bắt 78 % → 18/532 = 3.4 % |
| that | vi | 0.945 | 0.892 | 0.871 | bắt 68 % → 17/285 = 6.0 % |
| that | en | 0.986 | 0.971 | 0.975 | bắt 78 % → 18/532 = 3.4 % |
| that_x5 | vi | 0.945 | 0.915 | 0.876 | bắt 68 % → 7/285 = 2.5 % |
| that_x5 | en | 0.982 | 0.978 | 0.974 | bắt 78 % → 16/532 = 3.0 % |
| cap | vi | 0.955 | 0.889 | 0.872 | bắt 68 % → 32/285 = 11.2 % |
| cap | en | 0.984 | 0.966 | 0.974 | bắt 78 % → 21/532 = 3.9 % |
| cap_x5 | vi | 0.951 | 0.899 | 0.883 | bắt 68 % → 24/285 = 8.4 % |
| cap_x5 | en | 0.984 | 0.974 | 0.978 | bắt 78 % → 15/532 = 2.8 % |

## 2b. So ở cùng mức vu oan trên tệp thật cào (ngưỡng đặt ngay trên điểm tệp cào — chỉ để chẩn đoán, không phải ngưỡng dùng được)

Nếu thêm dữ liệu chỉ làm hạ điểm của cả miền «tệp cào» thì các ô dưới đây không đổi so với `goc`; nếu mô hình tách tốt hơn thì ô tăng.

| Biến thể | Ngôn ngữ | Bắt đổi giọng cào / tự nhiên ở vu oan cào 3 % | Bắt đổi giọng cào / tự nhiên ở vu oan cào 5 % | Bắt đổi giọng cào / tự nhiên ở vu oan cào 10 % |
|---|---|---|---|---|
| goc | vi | 48.9 % / 55.3 % | 53.3 % / 58.6 % | 59.3 % / 66.4 % |
| goc | en | 77.9 % / 69.2 % | 83.2 % / 77.5 % | 92.4 % / 89.8 % |
| am_cung_x5 | vi | 50.4 % / 60.3 % | 54.1 % / 63.6 % | 58.5 % / 68.1 % |
| am_cung_x5 | en | 80.2 % / 72.2 % | 86.3 % / 85.2 % | 90.8 % / 91.0 % |
| that | vi | 51.1 % / 62.6 % | 55.6 % / 66.4 % | 60.0 % / 69.3 % |
| that | en | 80.2 % / 75.5 % | 83.2 % / 86.0 % | 90.8 % / 92.2 % |
| that_x5 | vi | 51.1 % / 68.0 % | 54.1 % / 69.4 % | 60.0 % / 75.9 % |
| that_x5 | en | 80.2 % / 80.8 % | 84.7 % / 89.2 % | 91.6 % / 96.0 % |
| cap | vi | 47.4 % / 58.6 % | 51.1 % / 61.3 % | 61.5 % / 67.0 % |
| cap | en | 80.9 % / 76.8 % | 87.0 % / 85.5 % | 92.4 % / 92.8 % |
| cap_x5 | vi | 45.9 % / 57.0 % | 51.9 % / 61.9 % | 58.5 % / 69.4 % |
| cap_x5 | en | 83.2 % / 80.5 % | 87.8 % / 88.2 % | 93.1 % / 93.5 % |

## 3. Mô phỏng nhãn hệ thống (thay quyết định của đầu đổi giọng cả tệp trong lượt e2e, các kênh khác giữ nguyên)

Trên 2134 tệp cào được chấm ở lượt e2e (tệp thật ở đây gồm cả tệp khử ồn ứng dụng đã đổi nhãn 01; tiếng Anh chỉ có phần tệp lượt e2e lấy mẫu). Mẫu số gồm cả 165 tệp hệ thống trả 04 «vùng xám» — 04 không tính là vu oan, cũng không tính là bắt được.
Luật mô phỏng: đầu nổ khi điểm ≥ ngưỡng điểm — đúng cách sản phẩm xử lý một đầu chưa có bộ hiệu chỉnh xác suất. Sản phẩm thật dùng xác suất đã hiệu chỉnh (≥ 0,6 mới báo; 0,4–0,6 trả 04), nên dòng so sánh công bằng với các biến thể là «đầu sản phẩm, luật điểm», không phải dòng đầu tiên.

| Biến thể | Vu oan tệp thật vi | Vu oan tệp thật en | Vu oan chung | Bắt tệp đã sửa (Req 2) | Bắt tệp đổi giọng cả tệp |
|---|---|---|---|---|---|
| sản phẩm thật (lượt e2e, có hiệu chỉnh + vùng xám) | 39/305 = 12.8 % | 43/317 = 13.6 % | **82/622 = 13.2 %** | 911/1512 = 60.3 % | 137/209 = 65.6 % |
| đầu sản phẩm, luật điểm (mốc so sánh) | 41/305 = 13.4 % | 50/317 = 15.8 % | **91/622 = 14.6 %** | 933/1512 = 61.7 % | 147/209 = 70.3 % |
| tắt hẳn đầu này | 20/305 = 6.6 % | 35/317 = 11.0 % | **55/622 = 8.8 %** | 748/1512 = 49.5 % | 4/209 = 1.9 % |
| goc | 60/305 = 19.7 % | 55/317 = 17.4 % | **115/622 = 18.5 %** | 953/1512 = 63.0 % | 150/209 = 71.8 % |
| am_cung_x5 | 43/305 = 14.1 % | 47/317 = 14.8 % | **90/622 = 14.5 %** | 936/1512 = 61.9 % | 144/209 = 68.9 % |
| that | 49/305 = 16.1 % | 49/317 = 15.5 % | **98/622 = 15.8 %** | 935/1512 = 61.8 % | 145/209 = 69.4 % |
| that_x5 | 27/305 = 8.9 % | 47/317 = 14.8 % | **74/622 = 11.9 %** | 902/1512 = 59.7 % | 132/209 = 63.2 % |
| cap | 48/305 = 15.7 % | 49/317 = 15.5 % | **97/622 = 15.6 %** | 939/1512 = 62.1 % | 149/209 = 71.3 % |
| cap_x5 | 37/305 = 12.1 % | 46/317 = 14.5 % | **83/622 = 13.3 %** | 905/1512 = 59.9 % | 134/209 = 64.1 % |

## 4. So cặp với `goc` trên tệp thật cào

McNemar chính xác, hai phía, coi mỗi tệp là một cặp độc lập. Tệp cùng nhóm kênh không độc lập (vi chỉ 8 nhóm), nên p này lạc quan; hai cột cuối đếm theo nhóm kênh: số nhóm có số tệp vu oan giảm / tăng.

| Biến thể | Ngôn ngữ | chỉ `goc` vu oan | chỉ biến thể vu oan | p (theo tệp) | Nhóm kênh giảm | Nhóm kênh tăng |
|---|---|---|---|---|---|---|
| am_cung_x5 | vi | 16 | 1 | 0.0003 | 3 | 0 |
| am_cung_x5 | en | 11 | 0 | 0.0010 | 7 | 0 |
| am_cung_x5 | chung | 27 | 1 | 0.0000 | 10 | 0 |
| that | vi | 11 | 1 | 0.0063 | 4 | 1 |
| that | en | 8 | 0 | 0.0078 | 5 | 0 |
| that | chung | 19 | 1 | 0.0000 | 9 | 1 |
| that_x5 | vi | 33 | 0 | 0.0000 | 4 | 0 |
| that_x5 | en | 13 | 0 | 0.0002 | 8 | 0 |
| that_x5 | chung | 46 | 0 | 0.0000 | 12 | 0 |
| cap | vi | 13 | 1 | 0.0018 | 4 | 0 |
| cap | en | 9 | 0 | 0.0039 | 7 | 0 |
| cap | chung | 22 | 1 | 0.0000 | 11 | 0 |
| cap_x5 | vi | 24 | 1 | 0.0000 | 4 | 0 |
| cap_x5 | en | 16 | 2 | 0.0013 | 7 | 0 |
| cap_x5 | chung | 40 | 3 | 0.0000 | 11 | 0 |
