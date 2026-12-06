# Dòng tuyên bố giới hạn hàng 16 và 17: xin P0 duyệt câu chữ (P1, 06/12)

Theo thư P0 03/12 mục 6: chỉ hàng 16, 17 có dòng giới hạn. Dòng nằm ở `output_phu.tuyen_bo_gioi_han` của hồ sơ / PDF, **không phải cảnh báo**. P1 chưa cài; chờ P0 duyệt.

## Câu chữ đề nghị (lấy nguyên văn từ thư P0)

| hàng | dòng hiện có (`vaudit/k1.py` `not_impl`, khi bật dòng sự kiện âm) | dòng đề nghị |
|---|---|---|
| 16 Loại âm thanh | «Loại âm thanh: podcast / phát thanh / sách nói không tách được bằng lớp AudioSet — chỉ chặn nhạc / bài hát (nhạc không lời nhẹ, ambient có thể lọt: 3/6 đoạn thật bị chặn)» | «Loại âm thanh: hệ thống không tự nhận ra podcast, phát thanh, sách nói; người dùng không gửi loại tệp này.» |
| 17 Kiểu nói | «Kiểu nói: người lớn (trẻ em chỉ ghi số đo, không chặn)» | «Kiểu nói: hệ thống được xây và đo trên giọng người lớn, chưa đo trên giọng trẻ em.» |

- Phần nhạc / hát (hàng 16) và hát / la hét (hàng 17) vẫn do mô hình kiểm, ra 04 / cảnh báo như bảng. Vì vậy dòng mới không nhắc tới nhạc.
- Khi tắt dòng sự kiện âm (không có mô hình), hai dòng «không tự kiểm» cũ giữ nguyên.

## Sẽ sửa khi P0 duyệt

1. `vaudit/k1.py` `not_impl`: thay hai dòng trên.
2. `v6/product/test_ticket.py` `test_k1_events_partial_check_uses_k1_not_impl`:
   - đổi chuỗi mong đợi sang câu mới;
   - thêm kiểm tra rằng dòng nằm trong `tuyen_bo_gioi_han`, không nằm trong cảnh báo.
3. Chạy `test_ticket`, `selftest`, `test_pipeline_modes`.
