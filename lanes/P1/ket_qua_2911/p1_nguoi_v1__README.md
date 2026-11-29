# Thẻ bộ `p1_nguoi_v1`

- **Là gì:** bộ chọn dữ liệu độc lập cho **Hàng 19 (Số người nói ≤ 4)** — kiểm đủ 6 mức 1 / 2 / 3 / 4 / 5 / 6 người nói (cả `vi` lẫn `en`) để chọn hướng S2 / S3 / ECAPA mà không chạm bộ thiết kế `k1axes/p1_v1`, bộ chấm chung `k1axes/v2` hay fold test 3–4.
- **Ngày dựng:** 2026-11-29 · **Ai làm:** Huấn (P1) duyệt 29/11; mã `experts/P1/coverage/dung_bo_nguoi_19.py` (Antigravity).
- **Nguồn + giấy phép:** `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, đã qua lọc K1 gốc), tách kênh hoàn toàn khỏi `p1_tunhien_v1` (32 kênh `vi`, 25 kênh `en`). Chi tiết từng tệp: `provenance.jsonl`.
- **Cách làm:** chọn cửa sổ nhiều tiếng nói nhất bằng VAD năng lượng `k1.speech_mask` (độc lập với bộ đếm người nói); chuẩn hoá từng lượt −23 dBFS; ghép luân phiên bằng crossfade Hann 30 ms (không chèn khoảng số 0).
- **Nguồn nhãn:** số người nói từ chính số kênh khác nhau được ghép (`meta.speakers_all`); số giây tiếng nói thực mỗi người ghi ở `do_lai.loi_tung_nguoi_s`.
- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi` (chỉ thử K1, không học/chấm pipeline).
- **Hạn chế:** ghép lượt nhân tạo giữa các kênh độc lập (không phải hội thoại tự nhiên trong cùng phòng; nền phòng có thể đổi nhẹ giữa các lượt); chưa nghe tay kiểm tra từng tệp sau ghép.
- **Đã kiểm:** chạy `dung_bo_nguoi_19.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.

| ca | đáp án | số tệp |
|---|---|---|
| nguoi.1_nguoi | accept (–) | 30 |
| nguoi.2_nguoi | canh_bao (nhiều người nói) | 30 |
| nguoi.3_nguoi | canh_bao (nhiều người nói) | 24 |
| nguoi.4_nguoi | canh_bao (nhiều người nói) | 24 |
| nguoi.5_nguoi | 04 (quá 4 người nói) | 24 |
| nguoi.6_nguoi | 04 (quá 4 người nói) | 24 |
