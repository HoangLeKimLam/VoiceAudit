# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | W6B2M3 | 0.8170 | 0.4695 | 0.7130 | 0.3420 | 9 | 0.8597 | 0.6783 | 0.8308 | 0.6180 | 0.817 / 0.809 / 0.825 | 3/3 |
| cuoi | DM3L | 0.8175 | 0.5114 | 0.7156 | 0.3805 | 9 | 0.8562 | 0.6803 | 0.8282 | 0.6131 | 0.818 / 0.809 / 0.826 | 3/3 |
| cuoi | KC | 0.8176 | 0.4853 | 0.7156 | 0.3625 | 9 | 0.8566 | 0.6515 | 0.8292 | 0.5656 | 0.818 / 0.809 / 0.825 | 3/3 |
| cuoi | KCL | 0.8175 | 0.4585 | 0.7156 | 0.3247 | 9 | 0.8572 | 0.6287 | 0.8285 | 0.5176 | 0.818 / 0.809 / 0.826 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

**Cổng natvi KC (đặt trước, BAO_KC.md)** — mục 1, 4 so DM3L; mục 2, 3 so ứng viên W6B2M3

*KC*

- 1. 7b ≥ DM3L + 0,02 ở một ngôn ngữ; ngôn ngữ kia ≥ DM3L − 0,01: 7b vi 0.5114 → 0.4853, 7b en 0.6803 → 0.6515 ❌
- 2. 7a, 10g, 11g ≥ ứng viên − 0,005: 7a vi +0.0006, 10g vi +0.0026, 11g vi +0.0027, 7a en -0.0031, 10g en -0.0017, 11g en +0.0002 ✅
- 3. vu oan (vg + v03, tổng 3 nền) ≤ ứng viên + 1: vi 29 → 27, en 40 → 41 ✅
- 4. lãi 7b so DM3L dương cả 3 nền (ngôn ngữ đạt mục 1): vi -0.026 / -0.026 / -0.026; en -0.030 / -0.027 / -0.029 ❌
- (báo thêm) 10x vi 0.3625, en 0.5656; Req 4 vi 5.44 %, en 2.98 %

⇒ **KC: TRƯỢT**

*KCL*

- 1. 7b ≥ DM3L + 0,02 ở một ngôn ngữ; ngôn ngữ kia ≥ DM3L − 0,01: 7b vi 0.5114 → 0.4585, 7b en 0.6803 → 0.6287 ❌
- 2. 7a, 10g, 11g ≥ ứng viên − 0,005: 7a vi +0.0005, 10g vi +0.0026, 11g vi +0.0024, 7a en -0.0025, 10g en -0.0023, 11g en +0.0005 ✅
- 3. vu oan (vg + v03, tổng 3 nền) ≤ ứng viên + 1: vi 29 → 27, en 40 → 45 ❌
- 4. lãi 7b so DM3L dương cả 3 nền (ngôn ngữ đạt mục 1): vi -0.053 / -0.053 / -0.053; en -0.052 / -0.050 / -0.052 ❌
- (báo thêm) 10x vi 0.3247, en 0.5176; Req 4 vi 5.44 %, en 3.28 %

⇒ **KCL: TRƯỢT**


**Chẩn đoán AUC OOF KC (dương = đỉnh tại mối xoá thật, nhóm a)**

| ngôn ngữ | âm | n+ / n− | AUC |
|---|---|---|---|
| vi | mọi âm | 725 / 6149 | 0.873 |
| vi | tệp thật natvi | 725 / 631 | 0.857 |
| vi | tệp sửa (mép ghép / sửa khác) | 725 / 4504 | 0.867 |
| vi | tệp thật ngoài miền | 725 / 1014 | 0.909 |
| en | mọi âm | 861 / 8555 | 0.934 |
| en | tệp thật natvi | 861 / 890 | 0.938 |
| en | tệp sửa (mép ghép / sửa khác) | 861 / 6389 | 0.931 |
| en | tệp thật ngoài miền | 861 / 1276 | 0.944 |
