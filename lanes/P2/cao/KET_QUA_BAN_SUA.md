# Bản sửa 02 / 03 trên nhóm kênh mới và đối chứng công cụ 02 — THĂM DÒ

Sinh bởi `lanes/P2/cao/do_ban_sua.py`. Lượt chấm: v9F, điểm F, ngưỡng theo độ dài, GPU fp32 (`_p2_caovisua2_gpu`, `_p2_doichung02b_gpu`, `_p2_scrape_all_gpu`). Tệp tính: bộ mới 966, đối chứng 231, `scrapevi` đã sửa 932. Tệp K1 trả 04 (vẫn nằm trong mẫu số, tính là không bắt): mới 15, đối chứng 4, cũ 6.

Bảng A: 227 / 231 cặp có điểm ở cả hai bản (bỏ cặp có một bản bị K1 trả 04).

## A. Đối chứng công cụ 02: bản của nhóm so với bản P2 làm lại (cùng host, cùng họ, cùng tham số)

Điểm = điểm đầu cả tệp tương ứng của sản phẩm (đổi giọng / khử ồn). «Chỉ nhóm / chỉ P2»: số cặp mà chỉ một bản bị hệ thống gán 02 / 03.

| Loại · họ | Cặp | Điểm TB bản nhóm | Điểm TB bản P2 | Lệch TB | Lệch tuyệt đối TB | Tương quan | Bị bắt: nhóm → P2 | Chỉ nhóm / chỉ P2 |
|---|---|---|---|---|---|---|---|---|
| **giong_toan_cuc** | 135 | 0.898 | 0.898 | +0.000 | 0.001 | 1.00 | 84 → 84 (62 → 62 %) | 0 / 0 |
| **giong_toan_cuc, không kể V3** | 106 | 0.885 | 0.885 | +0.000 | 0.000 | 1.00 | 57 → 57 (54 → 54 %) | 0 / 0 |
| giong_toan_cuc · V1 | 21 | 0.944 | 0.944 | +0.000 | 0.000 | 1.00 | 19 → 19 (90 → 90 %) | 0 / 0 |
| giong_toan_cuc · V2 | 19 | 0.894 | 0.894 | +0.000 | 0.000 | 1.00 | 13 → 13 (68 → 68 %) | 0 / 0 |
| giong_toan_cuc · V3 | 29 | 0.944 | 0.945 | +0.001 | 0.005 | 0.97 | 27 → 27 (93 → 93 %) | 0 / 0 |
| giong_toan_cuc · V4 | 22 | 0.878 | 0.878 | +0.000 | 0.000 | 1.00 | 12 → 12 (55 → 55 %) | 0 / 0 |
| giong_toan_cuc · V5 | 21 | 0.869 | 0.869 | +0.000 | 0.000 | 1.00 | 10 → 10 (48 → 48 %) | 0 / 0 |
| giong_toan_cuc · V6 | 23 | 0.846 | 0.846 | +0.000 | 0.000 | 1.00 | 3 → 3 (13 → 13 %) | 0 / 0 |
| **nen_toan_cuc** | 92 | 0.874 | 0.873 | -0.000 | 0.006 | 1.00 | 44 → 43 (48 → 47 %) | 2 / 1 |
| nen_toan_cuc · N1 | 18 | 0.908 | 0.908 | +0.000 | 0.000 | 1.00 | 11 → 11 (61 → 61 %) | 0 / 0 |
| nen_toan_cuc · N2 | 18 | 0.865 | 0.865 | +0.000 | 0.000 | 1.00 | 9 → 9 (50 → 50 %) | 0 / 0 |
| nen_toan_cuc · N3 | 23 | 0.907 | 0.904 | -0.002 | 0.005 | 1.00 | 13 → 13 (57 → 57 %) | 1 / 1 |
| nen_toan_cuc · N5 | 33 | 0.836 | 0.837 | +0.001 | 0.013 | 0.99 | 11 → 10 (33 → 30 %) | 1 / 0 |

Không làm lại được: {'khong_co_ho_N7': 11, 'khong_co_ho_N4': 15, 'khong_ghi_thao_tac': 9} (`khong_co_ho_*`: họ không có trên máy; `khong_ghi_thao_tac`: tệp khử ồn ứng dụng đã đổi nhãn 01; `khong_dat_qc_*`: bản làm lại không qua cổng QC của P2).
Họ V3: cùng thư viện và cùng độ dịch cao độ đo được, nhưng sóng âm bản P2 khác bản nhóm (tương quan trung vị 0,19; các họ khác ≥ 0,999, N5 0,998 — số của lượt rà soát mã 29/11). Nhóm gọi thư viện theo cách P2 chưa lần ra; đọc riêng.

## B. Mức bắt (Req 2) theo loại: nhóm kênh cũ so với nhóm kênh MỚI

Loại 03 dựng bằng đúng hàm của nhóm ở cả hai bộ. Loại 02 của bộ mới dùng công cụ P2 dựng lại; cột «nhóm cũ · công cụ nhóm» chỉ tính các họ công cụ P2 cũng có (N1, N2, N3, N5, V1, V2, V3, V4, V5, V6; bỏ N4, N7) và chỉ tệp nhãn 02 / 03. Cột giữa (nhóm cũ, công cụ P2) là mốc so đúng nhất cho cột phải; bộ đối chứng chỉ có loại cả tệp. Ngoặc: khoảng 95 % theo nhóm kênh (bộ cũ chỉ 8 nhóm nên khoảng rộng).

| Loại | Nhóm CŨ · công cụ nhóm (`scrapevi`) | Nhóm CŨ · công cụ P2 (đối chứng) | Nhóm MỚI (`p2x_caovisua`) | Nhóm mới: ra 04 | Nhóm mới: số nhóm |
|---|---|---|---|---|---|
| giong_toan_cuc | 84/135 = 62.2 % (53.8–65.7) | 84/135 = 62.2 % (53.8–65.7) | **66/138 = 47.8 % (37.2–57.8)** | 22/138 | 37 |
| giong_cuc_bo | 91/128 = 71.1 % (54.3–81.9) | — | **96/138 = 69.6 % (60.9–77.6)** | 3/138 | 37 |
| nen_toan_cuc | 44/96 = 45.8 % (28.4–58.8) | 43/96 = 44.8 % (28.4–55.7) | **63/138 = 45.7 % (34.8–57.0)** | 34/138 | 37 |
| nen_cuc_bo | 61/79 = 77.2 % (68.1–85.5) | — | **114/138 = 82.6 % (74.3–90.5)** | 2/138 | 37 |
| xoa_loi | 33/173 = 19.1 % (12.5–28.6) | — | **29/138 = 21.0 % (14.4–27.7)** | 15/138 | 37 |
| ghep_thay | 101/180 = 56.1 % (51.6–64.5) | — | **68/138 = 49.3 % (38.8–59.7)** | 9/138 | 37 |
| ghep_thay · đoạn chèn từ cùng bản ghi | 50/110 = 45.5 % (39.3–51.9) | — | **54/123 = 43.9 % (34.7–53.8)** | 9/123 | 37 |
| ghep_thay · đoạn chèn từ bản ghi khác | 51/70 = 72.9 % (62.0–93.0) | — | **14/15 = 93.3 % (73.3–100.0)** | 0/15 | 9 |
| ghep_chen | 79/141 = 56.0 % (51.0–62.5) | — | **64/138 = 46.4 % (37.3–55.1)** | 8/138 | 37 |
| ghep_chen · đoạn chèn từ cùng bản ghi | 37/81 = 45.7 % (34.8–56.1) | — | **46/113 = 40.7 % (30.7–51.3)** | 7/113 | 37 |
| ghep_chen · đoạn chèn từ bản ghi khác | 42/60 = 70.0 % (62.3–81.0) | — | **18/25 = 72.0 % (56.0–88.9)** | 1/25 | 9 |
| Loại 03, trung bình đều theo loại | 43.7 % (trung bình 3 loại) | — | **38.9 % (trung bình 3 loại)** | — | — |
| Loại 02, trung bình đều theo loại | 64.1 % (trung bình 4 loại) | — | **61.4 % (trung bình 4 loại)** | — | — |
| **Tất cả, trung bình đều theo loại** | 55.4 % (trung bình 7 loại) | — | **51.8 % (trung bình 7 loại)** | — | — |
