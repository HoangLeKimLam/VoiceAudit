# P2 · Req 4 trên natvi / naten với ngưỡng «max», tách theo nguồn (thăm dò, 06/12)

Sinh bởi `lanes/P2/tham_do/req4_natvi_max.py`. OOF natvi / naten, nhãn đã sửa theo câu 7, luật điểm (không vùng xám), cùng thước với `ghep_thu`; điểm GPU fp32. Ngưỡng *max* = lớn hơn giữa ngưỡng tự nhiên và ngưỡng chỉ trên tệp thật ngoài đời (`lanes/P2/nguong_gop/mo_phong.py`). Khoảng 95 %: bootstrap theo người nói (`req_check.person_of`, 1000 lượt, hạt giống 0). Ngưỡng *max* dùng ghi âm cào (tập kiểm thử chung) nên đây là số thăm dò, không phải số nộp.

**Đọc cột VSS:** mọi tệp thật VSS bị vu oan đều thuộc một người nói (mục 2), nên tỉ lệ VSS thực chất là số của một người nói, và khoảng tin cậy của cả bộ natvi rộng vì khối này lên xuống cùng nhau.

Ngưỡng *max* lùi về ngưỡng tự nhiên khi một (ngôn ngữ, fold) có < 30 tệp ngoài đời ở các fold khác. Số tệp ngoài đời nhỏ nhất dùng cho một (ngôn ngữ, fold): {'b0/en': 87, 'b0/vi': 338, 'b1/en': 87, 'b1/vi': 338, 'r0/en': 87, 'r0/vi': 338, 'r1/en': 87, 'r1/vi': 338, 'h0/en': 87, 'h0/vi': 338, 'h1/en': 87, 'h1/vi': 338}; số cặp bị lùi: 0.

Baseline 7,0 % trong tài liệu (`ghep_thu --name ngansach3`) tính trên nhãn **cũ**; trên nhãn đã sửa, ngưỡng tự nhiên ở ns3 cho 4,9 %.

## 1. Req 4 và Req 2

| Bộ | Ngân sách | Ngưỡng | Req 4 cả bộ | Req 4 bỏ VSS | Vu oan tệp VSS | Vu oan nguồn khác | 01 gốc | vừa chuyển 01 | Req 2 |
|---|---|---|---|---|---|---|---|---|---|
| v6natvi | F | tự nhiên | 9,6 % (3,1–13,9) | 4,5 % (2,7–6,7) | 56 / 314 = 17,8 % | 23 / 510 = 4,5 % | 74 / 786 = 9,4 % | 5 / 38 = 13,2 % | 56,1 % |
| v6natvi | F | **max** | 7,5 % (1,6–11,6) | 2,7 % (1,4–4,4) | 48 / 314 = 15,3 % | 14 / 510 = 2,7 % | 59 / 786 = 7,5 % | 3 / 38 = 7,9 % | 51,4 % |
| v6natvi | ns3 | tự nhiên | 4,9 % (0,9–7,6) | 1,8 % (0,7–3,2) | 31 / 314 = 9,9 % | 9 / 510 = 1,8 % | 39 / 786 = 5,0 % | 1 / 38 = 2,6 % | 44,8 % |
| v6natvi | ns3 | **max** | 4,2 % (0,4–7,0) | 1,0 % (0,2–2,1) | 30 / 314 = 9,6 % | 5 / 510 = 1,0 % | 34 / 786 = 4,3 % | 1 / 38 = 2,6 % | 37,9 % |
| v6naten | F | tự nhiên | 7,1 % (4,9–9,5) | 7,1 % (4,9–9,5) | — | 44 / 623 = 7,1 % | 36 / 586 = 6,1 % | 8 / 37 = 21,6 % | 71,2 % |
| v6naten | F | **max** | 2,7 % (1,5–4,1) | 2,7 % (1,5–4,1) | — | 17 / 623 = 2,7 % | 15 / 586 = 2,6 % | 2 / 37 = 5,4 % | 60,8 % |
| v6naten | ns3 | tự nhiên | 3,2 % (1,8–4,8) | 3,2 % (1,8–4,8) | — | 20 / 623 = 3,2 % | 16 / 586 = 2,7 % | 4 / 37 = 10,8 % | 60,0 % |
| v6naten | ns3 | **max** | 1,6 % (0,7–2,8) | 1,6 % (0,7–2,8) | — | 10 / 623 = 1,6 % | 8 / 586 = 1,4 % | 2 / 37 = 5,4 % | 52,3 % |

## 2. natvi: kênh có dòng trên tệp vu oan (một tệp có thể có nhiều kênh)

| Ngân sách | Ngưỡng | Tệp vu oan | Theo kênh (mọi tệp) | Theo kênh (chỉ tệp VSS) | Tệp VSS vu oan theo người nói |
|---|---|---|---|---|---|
| F | tự nhiên | 79 | 03_ghep_giong_that 39, 02_giong_cuc_bo 20, 02_nen_cuc_bo 12, 02_giong_toan_cuc (cả tệp) 4, 02_nen_toan_cuc (cả tệp) 4 | 03_ghep_giong_that 35, 02_giong_cuc_bo 15, 02_nen_cuc_bo 5, 02_nen_toan_cuc (cả tệp) 1 | vss:nguyenkhangofficial 56 |
| F | **max** | 62 | 03_ghep_giong_that 39, 02_giong_cuc_bo 14, 02_nen_cuc_bo 6, 02_nen_toan_cuc (cả tệp) 2, 02_giong_toan_cuc (cả tệp) 1 | 03_ghep_giong_that 35, 02_giong_cuc_bo 11, 02_nen_cuc_bo 2 | vss:nguyenkhangofficial 48 |
| ns3 | tự nhiên | 40 | 03_ghep_giong_that 32, 02_giong_cuc_bo 3, 02_giong_toan_cuc (cả tệp) 2, 02_nen_toan_cuc (cả tệp) 2, 02_nen_cuc_bo 1 | 03_ghep_giong_that 29, 02_giong_cuc_bo 2 | vss:nguyenkhangofficial 31 |
| ns3 | **max** | 35 | 03_ghep_giong_that 32, 02_giong_cuc_bo 2, 02_nen_cuc_bo 1 | 03_ghep_giong_that 29, 02_giong_cuc_bo 1 | vss:nguyenkhangofficial 30 |
