# LO_CHU_V — bộ dò lỗ chữ V trong lặng gộp t5 (h09 pha C1) — **THĂM DÒ proxy**, không thay `ghep_thu`

Ngưỡng proxy = p99,6 (0,4 %) điểm max-cả-tệp cột xoá trên tệp thật goc cùng ngôn ngữ (vi không VSS; en mọi nguồn), gộp fold. Bắt = đỉnh ≥ ngưỡng trong ±100 ms quanh mốc xoá (mỗi mốc). Vu oan = % tệp thật vượt ngưỡng. Tệp dài: dùng ngưỡng clip (không lencal) → vu oan bị đánh giá thấp.

Ngưỡng 0,4 %: {"t5": {"vi": 0.6171, "en": 0.8343}, "t5v": {"vi": 0.7092, "en": 0.8815}}

## natvi / naten goc

| nhóm | n | t5 | t5v |
|---|---|---|---|
| vu oan en ami | 72 | 0.0 % | 0.0 % |
| vu oan en edacc | 192 | 0.0 % | 0.5 % |
| vu oan en voxp | 415 | 0.7 % | 0.5 % |
| vu oan vi VSS (dòng c) | 358 | 9.5 % | 7.5 % |
| vu oan vi celeb | 270 | 0.7 % | 0.7 % |
| vu oan vi vox | 111 | 0.9 % | 0.9 % |
| vu oan vi vsasv | 200 | 0.0 % | 0.0 % |
| xoá en không VSS | 594 | 24.6 % | 18.4 % |
| xoá en mọi nguồn | 594 | 24.6 % | 18.4 % |
| xoá vi VSS | 367 | 30.0 % | 25.9 % |
| xoá vi không VSS | 537 | 29.2 % | 23.8 % |
| xoá vi mọi nguồn | 904 | 29.5 % | 24.7 % |

## Bộ báo (t5 ở bộ = ghép fcombo + xoá tb 7 bản verify; t5v = + chữ V)

| bộ | nhóm | n | t5 | t5v |
|---|---|---|---|---|
| p4_catlang_B | vu oan en | 31 | 0.0 % | 12.9 % |
| p4_catlang_B | vu oan vi | 18 | 16.7 % | 0.0 % |
| p4_catlang_B | xoá en | 40 | 0.0 % | 7.5 % |
| p4_catlang_B | xoá en S1 | 10 | 0.0 % | 0.0 % |
| p4_catlang_B | xoá en S2 | 10 | 0.0 % | 0.0 % |
| p4_catlang_B | xoá en S3 | 10 | 0.0 % | 30.0 % |
| p4_catlang_B | xoá en S4 | 10 | 0.0 % | 0.0 % |
| p4_catlang_B | xoá vi | 32 | 28.1 % | 25.0 % |
| p4_catlang_B | xoá vi S1 | 8 | 25.0 % | 25.0 % |
| p4_catlang_B | xoá vi S2 | 8 | 37.5 % | 37.5 % |
| p4_catlang_B | xoá vi S3 | 8 | 50.0 % | 37.5 % |
| p4_catlang_B | xoá vi S4 | 8 | 0.0 % | 0.0 % |
| p4_xoakhop_mophong | xoá en | 103 | 4.9 % | 4.9 % |
| p4_xoakhop_mophong | xoá vi | 46 | 6.5 % | 4.3 % |
| p4_suatay_mophong | xoá en | 36 | 2.8 % | 19.4 % |
| p4_suatay_mophong | xoá vi | 13 | 0.0 % | 38.5 % |
| p4_vangtruoc | vu oan en | 70 | 0.0 % | 1.4 % |
| p4_vangtruoc | vu oan vi | 20 | 0.0 % | 0.0 % |
| p4_vangtruoc | xoá en | 42 | 9.5 % | 14.3 % |
| p4_vangtruoc | xoá en F | 14 | 14.3 % | 28.6 % |
| p4_vangtruoc | xoá en S1 | 14 | 7.1 % | 7.1 % |
| p4_vangtruoc | xoá en S4 | 14 | 7.1 % | 7.1 % |
| p4_vangtruoc | xoá vi | 12 | 0.0 % | 16.7 % |
| p4_vangtruoc | xoá vi F | 4 | 0.0 % | 50.0 % |
| p4_vangtruoc | xoá vi S1 | 4 | 0.0 % | 0.0 % |
| p4_vangtruoc | xoá vi S4 | 4 | 0.0 % | 0.0 % |
| p4_tachkenh | vu oan en | 472 | 0.0 % | 0.6 % |
| p4_tachkenh | vu oan vi | 480 | 5.6 % | 4.6 % |
| p4_tachkenh | xoá en | 476 | 13.4 % | 10.1 % |
| p4_tachkenh | xoá vi | 480 | 19.8 % | 16.7 % |
| p4_dieukien | vu oan en | 944 | 0.2 % | 1.8 % |
| p4_dieukien | vu oan vi | 960 | 3.0 % | 1.9 % |
| p4_dieukien | xoá en | 952 | 8.6 % | 5.9 % |
| p4_dieukien | xoá vi | 960 | 10.4 % | 8.1 % |
| p4_that_ngoai_datahive | vu oan vi | 117 | 0.9 % | 1.7 % |
| p4_that_ngoai_yodas2 | vu oan vi | 135 | 1.5 % | 0.0 % |
| p4_that_ngoai_icsi | vu oan en | 100 | 0.0 % | 2.0 % |
| p4_that_ngoai_cvvi | vu oan vi | 150 | 0.0 % | 0.0 % |
| p4_that_ngoai_cven | vu oan en | 150 | 0.0 % | 1.3 % |
| p4_tepdai_dev_vi | vu oan vi | 52 | 3.8 % | 7.7 % |
| p4_tepdai_dev_vi | xoá vi | 50 | 8.0 % | 16.0 % |
| p4_tepdai_dev_en | vu oan en | 19 | 0.0 % | 0.0 % |
| p4_tepdai_dev_en | xoá en | 19 | 5.3 % | 5.3 % |
| amilong | vu oan en | 24 | 0.0 % | 0.0 % |
| amilong | xoá en | 53 | 5.7 % | 1.9 % |

## T4.7 `p4_suatay_claude` — CHỈ BÁO (cấu hình đã khoá trước khi xem)

| bộ | nhóm | n | t5 | t5v |
|---|---|---|---|---|
| p4_suatay_claude | xoá en | 27 | 22.2 % | 22.2 % |
| p4_suatay_claude | xoá vi | 26 | 19.2 % | 15.4 % |

## Kết luận (h09 pha C1, 09/11)
Cấu hình khoá trước (dev catlang A); ngưỡng chuẩn hoá p99,8 (0,2 %): vi t5 0,696 / V 27,2 dB · en t5 0,872 / V 26,3 dB (`oof/t5v_nguong.json`).
**Không qua cổng:** proxy 7b (bắt mốc xoá @0,4 %) vi 29,5 → 24,7 %, en 24,6 → 18,4 % — gộp max làm ngưỡng 0,4 % của cột gộp lên bằng mức 0,2 % của t5 (vi 0,617 → 0,709, en 0,834 → 0,882), mà chữ V gần như không bắt mốc natvi / naten (bộ sinh đặt mối trong lời). Lợi chỉ ở kiểu fade: suatay_mophong xoá vi 0 → 38 %, en 3 → 19 %; catlang B en S3 0 → 30 %; vangtruoc F; tệp dài vi 8 → 16 % (vu oan 3,8 → 7,7 %). Vu oan tăng: dieukien en 0,2 → 1,8 %, ICSI 0 → 2 %, catlang B rut_lang en 0 → 13 %. T4.7 (chỉ báo): en 22 → 22 %, vi 19 → 15 % → **không giúp sửa tay Claude**.
→ Không đề xuất thay t5; chữ V chỉ giữ cho `signs.py`. Xác nhận chính thức bằng ghep_thu (lệnh ở h09 §8).
