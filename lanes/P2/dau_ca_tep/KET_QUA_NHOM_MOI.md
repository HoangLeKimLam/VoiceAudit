# Kiểm lại «đầu đổi giọng cả tệp học thêm tệp thật cào» trên nhóm kênh mới hoàn toàn — THĂM DÒ

Sinh bởi `lanes/P2/dau_ca_tep/kiem_nhom_moi.py`. Bộ đo: `p2x_caovi`, 273 tệp bản gốc / 37 nhóm kênh tiếng Việt. Đã kiểm bộ này không chung người nói, bản ghi, đoạn host, video hay kênh với scrapevi, scrapeen, natvi, naten. Biến thể và hệ số lặp đặt trước khi chấm bộ này; không tham số nào được chọn trên bộ này.
Điểm của đầu là thứ hạng so với tập học, nên thang điểm của các biến thể không so thẳng được với nhau; mọi so sánh dưới đây ở cùng luật ngưỡng hoặc cùng mức bắt.

## 1. Riêng đầu «đổi giọng cả tệp» ở ngưỡng theo luật hệ thống (fh = 0,005, đặt trên tệp thật tự nhiên)

Ngoặc: khoảng 95 % lấy mẫu lại theo nhóm kênh. Hai cột cuối là mức bắt trên tập tự nhiên và trên tệp cào CŨ đã sửa; mức bắt trên chính nhóm kênh mới ở mục 2b (nếu đã dựng bộ bản sửa).

| Biến thể | **Vu oan trên nhóm kênh MỚI (vi)** | Nhóm mới bị vu oan | Vu oan tệp thật cào cũ vi | Vu oan tệp thật tự nhiên vi (OOF) | Bắt đổi giọng tự nhiên vi (OOF) | Bắt đổi giọng trên tệp cào cũ vi |
|---|---|---|---|---|---|---|
| goc | **12/273 = 4.4 % (0.4–9.9)** | 4/37 | 39/285 = 13.7 % | 6/939 = 0.6 % | 483/700 = 69.0 % | 89/135 = 65.9 % |
| am_cung_x5 | **7/273 = 2.6 % (0.4–5.1)** | 4/37 | 36/285 = 12.6 % | 5/939 = 0.5 % | 476/700 = 68.0 % | 84/135 = 62.2 % |
| that_x5 | **0/273 = 0.0 % (0/37 nhóm; chặn trên 95 %: ≤ 8 % số nhóm)** | 0/37 | 7/285 = 2.5 % | 6/939 = 0.6 % | 489/700 = 69.9 % | 67/135 = 49.6 % |
| that_x5_du | **0/273 = 0.0 % (0/37 nhóm; chặn trên 95 %: ≤ 8 % số nhóm)** | 0/37 | — (đã học) | 7/939 = 0.7 % | 496/700 = 70.9 % | — (đã học) |

Theo fold người nói của bộ mới (tệp · vu oan của `goc`): fold 0: 0 · 0 · fold 1: 60 · 6 · fold 2: 48 · 5 · fold 3: 48 · 1 · fold 4: 117 · 0.

## 2. Độ nhạy theo ngưỡng (để biết con số ở mục 1 có mong manh không)

Mỗi ô: vu oan trên nhóm mới / mức bắt đổi giọng tự nhiên vi, khi ngưỡng đặt theo ngân sách fh (0,005 là ngân sách hệ thống; các mức khác chỉ để xem xu hướng, không phải đề xuất).

| Biến thể | fh = 0.0025 | fh = 0.005 | fh = 0.01 | fh = 0.02 | fh = 0.03 | Vu oan mới ở cùng mức bắt với `goc` | AUC đổi giọng tự nhiên / thật MỚI | Tệp mới sát dưới ngưỡng hệ thống (≤ 0,01 · ≤ 0,02) |
|---|---|---|---|---|---|---|---|---|
| goc | 10 / 65 % | 12 / 69 % | 23 / 75 % | 28 / 77 % | 32 / 78 % | 12/273 (bắt 69 %) | 0.910 | 8 · 19 |
| am_cung_x5 | 6 / 67 % | 7 / 68 % | 13 / 74 % | 26 / 77 % | 32 / 80 % | 10/273 (bắt 69 %) | 0.927 | 5 · 15 |
| that_x5 | 0 / 67 % | 0 / 70 % | 5 / 76 % | 8 / 80 % | 14 / 82 % | 0/273 (bắt 69 %) | 0.945 | 3 · 6 |
| that_x5_du | 0 / 68 % | 0 / 71 % | 3 / 76 % | 7 / 80 % | 12 / 82 % | 0/273 (bắt 69 %) | 0.946 | 3 · 5 |

## 2b. Mức bắt trên chính nhóm kênh mới (bộ `p2x_caovisua`: 135 tệp đổi giọng cả tệp / 37 nhóm, công cụ P2 dựng lại)

Cột «cùng mức vu oan»: ngưỡng đặt ngay trên điểm tệp thật MỚI để vu oan bằng đúng mức đó (chỉ để chẩn đoán, không phải ngưỡng dùng được). Nếu biến thể chỉ hạ điểm cả kiểu nguồn thì các cột này không đổi so với `goc`; nếu tách tốt hơn thì tăng.

| Biến thể | Vu oan tệp thật mới | **Bắt đổi giọng mới ở ngưỡng hệ thống** | Bắt ở vu oan mới 3 % | Bắt ở vu oan mới 5 % | Bắt ở vu oan mới 10 % | AUC đổi giọng mới / thật mới | Bị báo trong các loại sửa KHÁC (không đổi giọng cả tệp) |
|---|---|---|---|---|---|---|---|
| goc | 12/273 = 4.4 % | **78/135 = 57.8 % (48.4–66.7)** | 50.4 % | 62.2 % | 69.6 % | 0.921 | 40/819 = 4.9 % |
| am_cung_x5 | 7/273 = 2.6 % | **77/135 = 57.0 % (48.2–65.5)** | 57.0 % | 60.7 % | 71.1 % | 0.918 | 25/819 = 3.1 % |
| that_x5 | 0/273 = 0.0 % | **60/135 = 44.4 % (34.4–54.0)** | 58.5 % | 63.0 % | 73.3 % | 0.923 | 10/819 = 1.2 % |
| that_x5_du | 0/273 = 0.0 % | **59/135 = 43.7 % (33.6–53.7)** | 57.8 % | 60.0 % | 74.1 % | 0.915 | 9/819 = 1.1 % |

## 3. So cặp với `goc` trên nhóm kênh mới

Bằng chứng nên đọc là cột theo NHÓM KÊNH (kiểm định dấu chính xác, hai phía). p theo tệp (McNemar) lạc quan vì tệp cùng kênh không độc lập; ba biến thể so trên cùng một bộ, chưa hiệu chỉnh so sánh nhiều lần.

| Biến thể | Nhóm kênh giảm | Nhóm kênh tăng | p theo nhóm | chỉ `goc` vu oan (tệp) | chỉ biến thể vu oan (tệp) | p theo tệp |
|---|---|---|---|---|---|---|
| am_cung_x5 | 4 | 2 | 0.688 | 8 | 3 | 0.2266 |
| that_x5 | 4 | 0 | 0.125 | 12 | 0 | 0.0005 |
| that_x5_du | 4 | 0 | 0.125 | 12 | 0 | 0.0005 |

## 4. Mô phỏng nhãn hệ thống trên bộ mới (thay quyết định của riêng đầu này, các kênh khác giữ nguyên)

Trên 273 tệp của lượt e2e. Luật mô phỏng: đầu nổ khi điểm ≥ ngưỡng điểm. Bản sao của P2 (`goc`) học trên tập nhỏ hơn đầu sản phẩm nên KHÔNG bằng đầu sản phẩm; so đúng là `goc` → biến thể. Dòng «tắt hẳn đầu này» là sàn do các kênh khác gây ra: một biến thể chạm sàn nghĩa là đầu này không còn nổ trên bộ mới, không phải cả hệ thống đã đạt mức đó.

| Biến thể | Vu oan (02 / 03) | 04 vùng xám | Không ra 01 |
|---|---|---|---|
| sản phẩm thật (lượt e2e, có hiệu chỉnh + vùng xám) | **15/273 = 5.5 % (2.1–9.6)** | 36/273 = 13.2 % | 51/273 = 18.7 % |
| đầu sản phẩm, luật điểm | **14/273 = 5.1 % (1.7–9.1)** | 31/273 = 11.4 % | 45/273 = 16.5 % |
| tắt hẳn đầu này (sàn) | **8/273 = 2.9 % (0.4–6.2)** | 31/273 = 11.4 % | 39/273 = 14.3 % |
| goc | **20/273 = 7.3 % (2.6–13.6)** | 31/273 = 11.4 % | 51/273 = 18.7 % |
| am_cung_x5 | **15/273 = 5.5 % (2.2–9.3)** | 31/273 = 11.4 % | 46/273 = 16.8 % |
| that_x5 | **8/273 = 2.9 % (0.4–6.2)** | 31/273 = 11.4 % | 39/273 = 14.3 % |
| that_x5_du | **8/273 = 2.9 % (0.4–6.2)** | 31/273 = 11.4 % | 39/273 = 14.3 % |

## 5. Giới hạn phải đọc kèm

- **Mức bắt trên nhóm mới (mục 2b) dựa trên bản đổi giọng do P2 dựng lại** (`lanes/P2/cao/cong_cu_02.py`). Đối chứng cho thấy bản dựng lại cho điểm đầu đổi giọng trùng bản của nhóm (`lanes/P2/cao/KET_QUA_BAN_SUA.md`, mục A), nhưng chỉ phủ 6 họ công cụ trong bộ dựng của nhóm.
- **«Nhóm kênh chưa thấy», chưa phải «kiểu nguồn chưa thấy».** Bộ mới và tệp cào cũ cùng nền tảng, cùng chuỗi cào, cùng kiểu mã hoá; tập tự nhiên thì khác. Mô hình có thể đang học «tệp kiểu YouTube = thật» — hạ điểm cả tệp thật lẫn tệp sửa của kiểu nguồn này. Kết quả không nói gì về cuộc gọi, ứng dụng nhắn tin, thiết bị khác.
- **Vu oan của `goc` nằm ở ít nhóm** (xem dòng theo fold ở mục 1 và cột nhóm ở mục 3), nên hiệu ứng dựa trên vài nhóm kênh.
- **Một lần chạy, và học lại không cho đúng cùng một số.** Cùng công thức, cùng dữ liệu, `goc` lần 27/11 so với lần này: bắt đổi giọng tự nhiên vi 67,7 → 69,0 %; bắt trên tệp cào cũ vi 61,5 → 65,9 %; vu oan tệp thật cào cũ vi 40 → 39 tệp. Chưa tìm nguyên nhân (nghi do số luồng). Chênh lệch nhỏ hơn mức này không nên đọc là có thật.
- Vector của tệp cào trích bằng GPU fp32; chưa kiểm vector tập tự nhiên trong gói có cùng cấu hình trích hay không.
- Bộ cào là tập kiểm thử của nhóm: số ở đây là thăm dò để chọn hướng.
