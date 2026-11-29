# N1124 — mọi việc NGHE đã từng giao (Long hỏi 24/11)

| # | danh sách | ai phải nghe | số tệp / đoạn | dài mỗi tệp | nghe ±3 s quanh mốc | trạng thái | tệp danh sách |
|---|---|---|---|---|---|---|---|
| 1 | A1 — tệp thật đặt ngưỡng 0,5 % | Long (chỉ Long, phân việc 22/11) | 24 | 4–17 s | ≈ 2 phút (15–20 phút có nghe lại) | chưa nghe | `experts/P4/dem/N1124_DANH_SACH_NGHE.md` |
| 2 | Bộ nghe mù VSS (P0 thư 24/10 mục 6.1) | Long + Nhật, độc lập, không xem phổ; Claude bị cấm mở | 84 đoạn (33 bị báo, 33 đối chứng âm, 18 đối chứng dương) | Claude không được mở thư mục nên không đo | — | dựng xong 07/11, chưa gửi Nhật, chưa nghe | `VoiceAudit_dl/gui_nghe_vss/` |
| 3 | Nghe tay bộ cào vi dài (§2.5 mục 6) | P0 giao «Claude nghe» 13/11 → thay bằng nghe máy 15/11 | 48 | 70–605 s | ≈ 17 phút (108 chỗ sửa + 12 tệp thật) | nghe máy xong, 0 cờ; câu «chỗ sửa có lộ» máy KHÔNG trả lời được | `data_labels/v6/p4_cao_vi_dai/nghe_tay.tsv` (+ `_lo2b`) |
| 4 | Nghe tay bộ cào en dài | như #3 | 42 | 118–540 s | ≈ 10 phút | như #3 | `data/scrape/cao_en_dai/meta/nghe_ds.txt` (+ `_d5`) |
| 5 | Nghe tay bộ hội thoại vi | như #3 | 42 | 56–558 s | ≈ 10 phút | như #3 | `data/scrape/cao_vi_hoithoai/meta/ds_nghe24*.txt` |
| 6 | 5 bộ mô phỏng (hai kênh, hai micro, sau sửa, trùng lời, vị trí gần) | như #3 | 100 | 4–48 s | ≈ 19 phút | như #3 | `experts/P4/thay_nguoi/sinh_o/danh_sach_nghe.tsv` |
| 7 | Bộ sửa tay mô phỏng | như #3 | 24 | 6–599 s | ≈ 4 phút | như #3 | `data_labels/v6/p4_suatay_mp/nghe_may.tsv` |
| 8 | Luận Sách (nghi giọng máy) | như #3 | 7–8 bản ghi / 2 nguồn | 384–543 s | ≈ 2 phút (chỉ cần nghe 2 nguồn) | nghe máy nghiêng «giọng máy», giữ cờ; bỏ 8 bản ghi không làm ô nào thiếu | manifest `p4_cao_vi_dai`, `tam_loai` |
| 9 | app_zoom (cổng ồn ứng dụng) | như #3 | 315 bản ghi / 45 nguồn | 118–598 s | ≈ 45 phút theo nguồn | nghe máy đề xuất nhận 23 / 45, giữ cờ 20 | manifest `p4_cao_en_dai_d5`, `tam_loai` |

Thời lượng «±3 s quanh mốc» = 6 s mỗi chỗ sửa + 5 cửa sổ 6 s mỗi tệp thật (đúng cách nghe máy đã làm); nghe trọn thì #3–#9 mất ~43 giờ.
Ghi chú: «nghe mù 15 đỉnh đuôi» (m02, 11/11) đã được thay bằng #1.
