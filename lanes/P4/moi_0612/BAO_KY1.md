# BAO KY1 — định giá mối xoá «kỹ»: đỉnh cao nhất của tệp có trúng mối không (đặt trước, 06/12 21:50)

Luồng định giá thuần CPU. Không dựng mô hình, không chạy thước cuối mới. Mã: `experts/P4/n1206/ky1/ky1.py`. Báo cáo: `experts/P4/dem/N1206_KY1.md`. Job: `9f_ky1_01_dinh_gia` (CPU, trong cây DU qua `mt.sh`).

## Số đã thấy trước khi đặt cổng

- 109 mối `xoa_loi_ky` vi, hệ thống bắt 12, sót 97 (HUONG_FABLE_0612 §0).
- A3R: tệp kỹ = cắt ở lặng dài + qua 0 + làm mượt 20–50 ms + room tone cả tệp + một bước tẩy (chuẩn hoá 53 / aac_64 53 / aac_128 48 / mp3_96 46 trên 200 bản).
- Chưa thấy bất kỳ số nào về vị trí đỉnh cột xoá trong tệp kỹ.

## Cách đo (chính xác)

- Tập: natvi, `cfg == goc` (bỏ mọi `app_*`), bỏ nguồn VSS (`drop_real_src=("vss",)`), bỏ tệp bị loại khỏi chỉ số trên thước cuối (`RC.constraint_reasons(rec) is not None`). Tệp sửa có ≥ 1 mối xoá đoạn (`RC.is_segment(e) and RC.edit_type(e) == "xoa"`); mốc mối = `RC.joint_of(e)`.
- Cột xoá: cột 1 của bound `gt_p4_w6b2m3_<s>_ns005` (= OOF `h6w6b2m3_<s>` cột 1, kiểm bằng nhau trên mọi tệp; nếu lệch thì dùng OOF và ghi rõ). Bảng phụ: `gt_p4_w6b2m3mulcqg_<s>_ns005` (= `h6w6b2m3mulcqg_<s>`). Nền `vft4v / vft4vs1 / vft4vs2`.
- Đỉnh: khung d có điểm lớn nhất cả tệp, thời điểm (d + 0,5)·DT. Đỉnh 2, 3: lặp argmax sau khi xoá ±0,5 s quanh các đỉnh đã lấy (các đỉnh cách nhau ≥ 0,5 s).
- Trúng hạng 1: |t đỉnh 1 − mốc| ≤ 0,5 s với ít nhất một mối xoá thật của tệp. Trúng top-2 / top-3: một trong 2 / 3 đỉnh trúng.
- Trạng thái thước cuối: bản ghi A2X + A1R (như `a4t.recs`, `PHAN_VI = higher`, `TACH_XOA`), mối «bắt» = có dòng xoá sống `seg_match`. Tệp «đang sót» = không mối xoá nào của tệp được bắt.
- Ngưỡng kênh xoá của fold: `ctx.th("b1", mb[:,1] tệp thật, 0,005)` theo (ngôn ngữ, fold) — đúng ngưỡng 0,5 % của thước cuối. Báo logit(đỉnh 1) − logit(ngưỡng).
- Tách theo: mức (kỹ = `*_ky`, vụng = `*_vung`, đa thao tác = `da_*`, thường = còn lại), kiểu tẩy (`tay_*` trong `meta.thu_thuat`), nguồn (`meta.source`), trạng thái thước cuối.
- Tệp kỹ đang sót mà đỉnh 1 không trúng: vị trí đỉnh 1 = đầu / cuối tệp (≤ 0,5 s từ mép tệp), mép đoạn ghép thật (≤ 0,5 s), gần mối (0,5–2 s), chỗ khác; và năng lượng tại đỉnh so p90 khung của tệp (lặng < −25 dB / vừa / giữa lời ≥ −10 dB).
- Đối chứng (chỉ meta): `thu_thuat` của tệp THẬT đặt ngưỡng vi (`ctx.real`, lang vi) và của tập học cột xoá — đếm tệp mang room tone / tẩy / chuẩn hoá / mã hoá lại mà không có vết cắt.

## Cổng (đặt sẵn, không đổi)

**K1: ≥ 50 % tệp `xoa_loi_ky` vi (nền DU, TB 3 nền) có đỉnh cao nhất của cột xoá trong ±0,5 s quanh mối thật.** Dưới 50 % ⇒ đóng hướng, ghi số.

Mọi bảng khác (top-2 / top-3, MULCQG, theo nhóm, vị trí) là mô tả, không phải cổng, không dùng để chọn gì.

Nếu K1 qua: không dựng bộ dò; chỉ viết đề xuất bước tiếp + trần lãi (số mối kỹ đang sót có đỉnh hạng 1 trúng mối, và số tệp thật vi sẽ bị nâng nhầm nếu bộ dò mức tệp sai 1 % / 5 %).

## Kết quả (job `9f_ky1_01_dinh_gia`, 21:53, rc 0)

**K1 TRƯỢT: 45,6 % (48,6 / 44,0 / 44,0 theo nền; 109 tệp) < 50 % ⇒ đóng hướng.** Tệp kỹ đang sót: 38,4 %. MULCQG_DU cho tệp kỹ đúng các số trên. Đối chứng «che giấu mà không sửa»: 0 / 521 tệp thật đặt ngưỡng, 0 tệp thật trong `tam_b2`. Chi tiết: `experts/P4/dem/N1206_KY1.md`.
