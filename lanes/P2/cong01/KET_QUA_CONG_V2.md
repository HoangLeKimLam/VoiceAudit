# Cổng 01 bản 2 — THĂM DÒ trên 47 nhóm kênh tiếng Anh mới (GPU fp32, OOF)

Sinh bởi `lanes/P2/cong01/cong_v2.py`. Biến thể C của bản 1 (đặc trưng điểm kênh, mạng hai lớp, 3 hạt giống). **v1** = học tự nhiên + bộ cào cũ (như gói `cong01_v1`, học lại) · **v2** = thêm `p2x_caoen` + `p2x_caoensua`, trừ các nhóm luật crc32 của `giu_rieng.py` sẽ giữ riêng. **Số thăm dò** (tập kiểm thử của cả nhóm).

- Tự nhiên 8684 tệp · ngoài đời cũ 2603 tệp · mới: mọi nhóm 373 thật + 1298 sửa / 47 nhóm · nhóm vào học ở v2 (OOF) 191 thật + 660 sửa / 23 nhóm · nhóm crc32 giữ (không vào học) 182 thật + 638 sửa / 24 nhóm.
- Bảng tập mới chỉ tính tệp mà bước nhận dạng ngôn ngữ ra «en» (như `tham_do/bat_sua_en.py`): bỏ 9 tệp mới bị nhận là «vi» (chúng vẫn vào học ở v2 nếu nhóm không bị giữ).
- Ngưỡng cổng: phân vị 90 % điểm cổng tệp thật tự nhiên cùng ngôn ngữ, fold khác. Khoảng 95 %: bootstrap theo nhóm kênh.
- Với v1 mọi nhóm mới là nguồn chưa thấy. Với v2 chỉ hàng «nhóm crc32 giữ» là nguồn chưa thấy; hàng «OOF» cùng nguồn ở fold khác.

## 1. AUC (sửa so với thật)

| Bản | Tự nhiên vi / en | Ngoài đời cũ vi / en | Mới en: mọi nhóm | Mới en: nhóm vào học ở v2 (OOF) | Mới en: nhóm crc32 giữ (không vào học) |
|---|---|---|---|---|---|
| v1 | 0,848 / 0,936 | 0,861 / 0,909 | 0,884 | 0,880 | 0,890 |
| v2 | 0,850 / 0,936 | 0,861 / 0,908 | 0,890 | 0,884 | 0,896 |

## 2. Cổng báo «có dấu vết» (ngưỡng tự nhiên 90 %)

| Bản | Tập mới en | Tệp thật bị báo (đích ≤ 10 %) | Bản sửa được báo |
|---|---|---|---|
| v1 | mọi nhóm | 18,8 % (14,0–23,9) | 80,1 % (77,0–83,1) |
| v1 | nhóm vào học ở v2 (OOF) | 17,8 % (10,9–24,9) | 77,7 % (73,0–82,3) |
| v1 | nhóm crc32 giữ (không vào học) | 19,8 % (12,9–27,7) | 82,6 % (79,3–86,0) |
| v2 | mọi nhóm | 18,0 % (13,6–23,1) | 81,0 % (77,9–83,8) |
| v2 | nhóm vào học ở v2 (OOF) | 16,2 % (10,3–22,6) | 78,6 % (73,7–83,5) |
| v2 | nhóm crc32 giữ (không vào học) | 19,8 % (13,0–27,6) | 83,4 % (80,5–86,4) |

## 3. Cắm cổng vào nhãn hệ thống (ngưỡng kênh tự nhiên)

| Ngân sách | Cổng | Tập mới en | Vu oan tệp thật | Bắt bản sửa | Req 4 natvi | Req 2 natvi | Req 4 naten | Req 2 naten |
|---|---|---|---|---|---|---|---|---|
| F | không cổng | mọi nhóm | 15,8 % (10,5–22,3) | 71,0 % (67,7–74,0) | 9,6 % | 56,1 % | 7,1 % | 71,2 % |
| F | không cổng | nhóm vào học ở v2 (OOF) | 17,8 % (9,8–28,0) | 72,6 % (68,5–76,4) | ↑ | ↑ | ↑ | ↑ |
| F | không cổng | nhóm crc32 giữ (không vào học) | 13,7 % (8,0–20,7) | 69,4 % (64,8–73,9) | ↑ | ↑ | ↑ | ↑ |
| F | v1 | mọi nhóm | 8,8 % (6,0–12,4) | 66,0 % (62,5–69,3) | 7,3 % | 48,6 % | 4,0 % | 69,2 % |
| F | v1 | nhóm vào học ở v2 (OOF) | 9,4 % (5,2–14,5) | 66,1 % (61,1–70,8) | ↑ | ↑ | ↑ | ↑ |
| F | v1 | nhóm crc32 giữ (không vào học) | 8,2 % (4,1–13,0) | 66,0 % (61,4–70,5) | ↑ | ↑ | ↑ | ↑ |
| F | v2 | mọi nhóm | 9,4 % (6,1–13,4) | 66,9 % (63,3–70,3) | 7,2 % | 48,9 % | 4,3 % | 69,2 % |
| F | v2 | nhóm vào học ở v2 (OOF) | 9,9 % (5,0–16,1) | 67,1 % (62,1–72,0) | ↑ | ↑ | ↑ | ↑ |
| F | v2 | nhóm crc32 giữ (không vào học) | 8,8 % (4,4–13,7) | 66,6 % (62,0–71,0) | ↑ | ↑ | ↑ | ↑ |
| ns3 | không cổng | mọi nhóm | 8,0 % (4,9–11,5) | 57,1 % (53,3–60,8) | 4,9 % | 44,8 % | 3,2 % | 60,0 % |
| ns3 | không cổng | nhóm vào học ở v2 (OOF) | 8,4 % (4,1–14,0) | 58,3 % (53,1–63,5) | ↑ | ↑ | ↑ | ↑ |
| ns3 | không cổng | nhóm crc32 giữ (không vào học) | 7,7 % (3,9–12,1) | 55,8 % (50,7–61,2) | ↑ | ↑ | ↑ | ↑ |
| ns3 | v1 | mọi nhóm | 5,4 % (3,1–8,1) | 55,5 % (51,7–59,1) | 4,2 % | 39,9 % | 2,7 % | 59,3 % |
| ns3 | v1 | nhóm vào học ở v2 (OOF) | 4,7 % (2,1–7,6) | 55,6 % (50,4–60,5) | ↑ | ↑ | ↑ | ↑ |
| ns3 | v1 | nhóm crc32 giữ (không vào học) | 6,0 % (2,5–10,3) | 55,3 % (50,4–60,4) | ↑ | ↑ | ↑ | ↑ |
| ns3 | v2 | mọi nhóm | 6,2 % (3,7–9,1) | 55,9 % (52,2–59,5) | 4,1 % | 40,2 % | 2,7 % | 59,2 % |
| ns3 | v2 | nhóm vào học ở v2 (OOF) | 5,8 % (2,5–9,6) | 56,2 % (51,1–61,3) | ↑ | ↑ | ↑ | ↑ |
| ns3 | v2 | nhóm crc32 giữ (không vào học) | 6,6 % (3,0–10,9) | 55,5 % (50,4–60,7) | ↑ | ↑ | ↑ | ↑ |

Đọc bảng:
- So với đường «max» (`lanes/P2/tham_do/KET_QUA_MAX_NOI.md`, cùng hai bộ, hàng «mọi nhóm»): ở ns3 tự nhiên 8,0 % vu oan / 57,1 % bắt, «max» cũ 4,6 % / 48,7 %; mỗi điểm vu oan giảm tốn khoảng 2,5 điểm bắt. Cổng tốt hơn khi tỉ giá của nó thấp hơn.
- Hàng «nhóm crc32 giữ» của v2 là phép đo sạch duy nhất cho v2; hàng «mọi nhóm» của v2 lạc quan hơn.
- Loại 02 của `p2x_caoensua` do công cụ P2 dựng lại; cổng v2 học chính các công cụ đó ở nhóm khác, nên mức bắt 02 của v2 có thể lạc quan so với công cụ ngoài đời thật.
