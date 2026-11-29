# Đặt ngưỡng kênh đoạn trên cả tệp thật ngoài đời — THĂM DÒ

Sinh bởi `lanes/P2/chuan_hoa/nguong_ngoai_doi.py`. Tự nhiên: 9010 tệp natvi + naten (điểm khung OOF). Cào: 2134 tệp của lượt e2e `_p2_scrape_all_gpu` (GPU fp32). Mô hình và ngưỡng của fold k không thấy người nói / nhóm kênh fold k. Bộ cào là tập kiểm thử của nhóm.

**Kiểm mô phỏng:** giải mã lại bằng ngưỡng sản phẩm cho đúng nhãn của lượt e2e ở 2131/2134 tệp (vu oan mô phỏng 83/622 = 13.3 %, sản phẩm 82/622 = 13.2 %).

## 1. Nhãn tệp theo từng cách đặt ngưỡng kênh đoạn

| Ngưỡng kênh đoạn · đầu cả tệp | Tự nhiên: vu oan tệp thật vi · en (OOF) | Tự nhiên: bắt tệp sửa vi · en (OOF) | **Cào: vu oan tệp thật vi · en · chung** | **Cào: bắt tệp sửa** |
|---|---|---|---|---|
| sp (ngưỡng sản phẩm) · đầu như sản phẩm | — | — | 39/305 = 12.8 % · 44/317 = 13.9 % · **83/622 = 13.3 %** | **912/1512 = 60.3 %** |
| tn · đầu như sản phẩm | 164/939 = 17.5 % · 86/679 = 12.7 % | 2287/4261 = 53.7 % · 2318/3131 = 74.0 % | 39/305 = 12.8 % · 44/317 = 13.9 % · **83/622 = 13.3 %** | **913/1512 = 60.4 %** |
| tn+cao · đầu như sản phẩm | 152/939 = 16.2 % · 72/679 = 10.6 % | 2240/4261 = 52.6 % · 2215/3131 = 70.7 % | 38/305 = 12.5 % · 32/317 = 10.1 % · **70/622 = 11.3 %** | **904/1512 = 59.8 %** |
| max · đầu như sản phẩm | 137/939 = 14.6 % · 57/679 = 8.4 % | 2101/4261 = 49.3 % · 2045/3131 = 65.3 % | 32/305 = 10.5 % · 19/317 = 6.0 % · **51/622 = 8.2 %** | **827/1512 = 54.7 %** |
| tn · đầu đổi giọng học lại (`that_x5`) | 165/939 = 17.6 % · 86/679 = 12.7 % | 2336/4261 = 54.8 % · 2329/3131 = 74.4 % | 27/305 = 8.9 % · 48/317 = 15.1 % · **75/622 = 12.1 %** | **904/1512 = 59.8 %** |
| tn+cao · đầu đổi giọng học lại (`that_x5`) | 153/939 = 16.3 % · 72/679 = 10.6 % | 2291/4261 = 53.8 % · 2228/3131 = 71.2 % | 26/305 = 8.5 % · 37/317 = 11.7 % · **63/622 = 10.1 %** | **893/1512 = 59.1 %** |
| max · đầu đổi giọng học lại (`that_x5`) | 139/939 = 14.8 % · 57/679 = 8.4 % | 2153/4261 = 50.5 % · 2060/3131 = 65.8 % | 20/305 = 6.6 % · 24/317 = 7.6 % · **44/622 = 7.1 %** | **818/1512 = 54.1 %** |

## 2. Từng kênh đoạn trên bộ cào: số tệp thật bị báo (trên 622) · tỷ lệ bắt tệp có đúng loại thao tác đó

| Ngưỡng | ghep | xoa | den | voi |
|---|---|---|---|---|
| sp | 6 · 41 % | 2 · 8 % | 19 · 76 % | 27 · 80 % |
| tn | 6 · 41 % | 2 · 8 % | 19 · 76 % | 27 · 80 % |
| tn+cao | 5 · 40 % | 1 · 9 % | 15 · 76 % | 20 · 77 % |
| max | 5 · 38 % | 1 · 8 % | 7 · 72 % | 8 · 61 % |

Cột ghep và xoa dùng chung mẫu số «tệp có ghép hoặc xoá» (nhãn không tách hai loại), nên tỷ lệ bắt của từng kênh thấp là bình thường.

## 3. Ngưỡng trung bình trên 5 fold (trước khi chỉnh theo độ dài)

| Ngưỡng | Ngôn ngữ | ghep | xoa | den | voi |
|---|---|---|---|---|---|
| tn | vi | 0.987 | 0.944 | 0.409 | 0.692 |
| tn | en | 0.867 | 0.858 | 0.515 | 0.227 |
| tn+cao | vi | 0.985 | 0.942 | 0.611 | 0.798 |
| tn+cao | en | 0.924 | 0.872 | 0.725 | 0.620 |
| max | vi | 0.987 | 0.953 | 0.787 | 0.913 |
| max | en | 0.959 | 0.878 | 0.904 | 0.970 |
